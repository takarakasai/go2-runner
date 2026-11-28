//! `policy --sim` — 学習済み方策を MuJoCo（misa-plant-mujoco）で閉ループに
//! 回す。実機と**同じ** NaturalController・同じ脚オドメトリ・同じデコードを
//! 通すので、ここが歩けば「実機に送るバイトと同じ計算」が歩いている。
//! 違うのは Plant だけ（DDS ↔ MuJoCo）。
//!
//! Python の `sim2sim_mit_go2_mujoco.py --natural-walk` と同じ構造
//! （物理 2 ms × 10 = 50 Hz 推論、ZOH、毎物理周期の τ_ff）だが、物理は
//! articara の MJCF 出力（go2.misa の armature 0.01 / damping 2.0 /
//! effort 23.7・45.43 を含む）で、あちらの go2.xml とは別実装。
//!
//! ```text
//! export MUJOCO_DYNAMIC_LINK_DIR=$HOME/.mujoco/mujoco-3.8.0/lib
//! cargo run --release --features sim -- policy --sim \
//!   --model .../exported/policy.onnx --viz --viz-endpoint tcp/127.0.0.1:7447
//! ```
//!
//! articara（`cargo run --release --features viz`、モデルに go2.misa を
//! 開く）の Live gait feed で同じキー / エンドポイントを入れると、指令
//! （planned、ゴースト）と MuJoCo の実測（measured）が重なって描かれる。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use misa_plant_mujoco::{MujocoPlant, SimOptions};
use misa_policy_runner::go2::{dc_motor_clip, effort_limit_isaac, GO2_TO_ISAAC, ISAAC_TO_GO2};
use misa_policy_runner::{ObsInput, PolicyTick};
use misa_runner::jointvec::JointVec;
use misa_runner::misa_core::{AxisId, Command, ControlMode, Observation, Plant};
use misa_runner::viz;

use crate::estimator::LegOdometry;
use crate::go2_plant::{go2_axes, MISA_TO_GO2};
use crate::watchers::{ContactWatch, TrackWatch};

use crate::policy::{
    check_contract_flags, cmd_clamp, rate_limit_cmd, spawn_keyboard, world_to_body,
    yaw_from_quat_wxyz, Args, Ctl, Dither, HeadingServo, SimFault, TRACK_DES_MIN_RAD,
    TRACK_MEAS_MAX_RAD,
};

const CONTROL_DT: f64 = 0.002;
const DECIMATION: u64 = 10;
/// 転倒判定: 高さがここを割るか、roll/pitch がここを超えたら止める。
const FALL_HEIGHT_M: f64 = 0.12;
/// この sim（go2.misa、粘性 2.0）で安定に歩ける |vx| の実測上限より一段下。
/// Pure 契約は 0.7 まで歩き 0.8 で転倒したので、余裕を見て 0.6。
const SIM_SAFE_VX_MAX: f64 = 0.6;
/// 受動粘性の既定 [N·m·s/rad]。Unitree 公式 MuJoCo モデルの値。
const DEFAULT_JOINT_DAMPING: f64 = 0.1;
const FALL_TILT_RAD: f64 = 1.0;
/// `--suspend` のときに胴体を溶接する高さ [m]。既定姿勢で脚は胴体の
/// 0.31 m 下、伸ばしきっても 0.45 m 下なので、0.75 m なら**どの姿勢でも
/// 足が床に届かない**（吊り台の条件）。
const SUSPEND_HEIGHT_M: f64 = 0.75;

/// 吊り台の MJCF。胴体 `body` を**初期姿勢のまま**世界へ溶接する。
///
/// `relpose` は書かない — MuJoCo の weld は四元数部が全 0 のとき
/// `qpos0` の相対姿勢を使う仕様で、それがちょうど「生成時の位置に貼る」。
/// `relpose="0 0 0.75 1 0 0 0"` と書くと **body2(=world) の body1 系での
/// 姿勢**という逆向きの意味になり、胴体は落ちる（実測した）。
///
/// **なぜ閉じて開き直すのか**: `extra_worldbody_xml` は `</worldbody>` の
/// 直前へ逐語で差し込まれる唯一の入口で、`<equality>` は worldbody の中に
/// 置けない。MJCF は最上位の節の繰り返しを許すので、ここで worldbody を
/// 閉じ、equality を書き、worldbody を開き直す（生成側の `</worldbody>`
/// が後者を閉じる）。差し込み位置が変わったら拘束が効かなくなるが、
/// `run` が起動直後に胴体が落ちないことを実測して確かめる。
fn suspend_mjcf(body: &str) -> String {
    format!(
        "\n    <!-- 吊り台（立ち上げ手順 4・5）: 胴体を世界へ溶接する -->\n\
         </worldbody>\n\
         <equality>\n\
         \x20 <weld name=\"gantry\" body1=\"{body}\" \
         solimp=\"0.9999 0.9999 0.001 0.5 2\" solref=\"0.001 1\"/>\n\
         </equality>\n\
         <worldbody>\n"
    )
}

/// misa 軸 i（脚順 FL,FR,RL,RR × h/t/c）→ Isaac index（型順）。
fn misa_to_isaac(i: usize) -> usize {
    (i % 3) * 4 + i / 3
}

/// rpy（ZYX オイラー角）→ クォータニオン (w,x,y,z)。
/// MujocoPlant の `Imu` は rpy しか運ばないので、観測の組み立て側で戻す。
fn quat_from_rpy(rpy: [f64; 3]) -> [f64; 4] {
    let q = nalgebra::UnitQuaternion::from_euler_angles(rpy[0], rpy[1], rpy[2]);
    [q.w, q.i, q.j, q.k]
}

/// `tcp/127.0.0.1:7447` のような zenoh エンドポイントから `host:port` を取る。
fn socket_addr_of(endpoint: &str) -> Option<String> {
    let rest = endpoint.split_once('/').map(|(_, r)| r).unwrap_or(endpoint);
    let addr = rest.split(['?', '#']).next().unwrap_or(rest);
    addr.contains(':').then(|| addr.to_string())
}

/// 待ち受けポートが空いているかを先に見る。埋まっていたら、誰が掴んで
/// いるかの調べ方と逃げ道まで書いたエラーを返す（zenoh 由来の
/// "Address already in use" だけだと対処が分からない）。
fn check_viz_port(endpoint: &str) -> Result<(), String> {
    let Some(addr) = socket_addr_of(endpoint) else {
        return Ok(()); // tcp 以外（udp/unixsock など）は判定しない
    };
    match std::net::TcpListener::bind(&addr) {
        Ok(l) => {
            drop(l);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => Err(format!(
            "viz の待ち受け {endpoint} は既に使われています（{addr}）。\n\
             go2-run 側が listen する側なので、このポートは空いている必要があります。\n\
             よくある原因: (1) ROS 2 の rmw_zenoh ルータ rmw_zenohd が 7447 を使っている\n\
             （zenoh ルータの既定ポート。ROS 2 を使うなら止めずに別番号へ逃げる）、\n\
             (2) 前回の go2-run がまだ生きている、(3) articara の Live feed を Connect では\n\
             なく Listen にしている。\n\
             誰が掴んでいるか:  ss -tlnp | grep {port}    （または lsof -i :{port}）\n\
             別ポートで逃げる:  GO2_VIZ_ENDPOINT=tcp/127.0.0.1:{next_port} ./scripts/policy_sim.sh …\n\
             （articara 側の endpoint も同じ番号に合わせる）",
            port = addr.rsplit(':').next().unwrap_or("7447"),
            next_port = addr
                .rsplit(':')
                .next()
                .and_then(|p| p.parse::<u16>().ok())
                .map(|p| p.saturating_add(1))
                .unwrap_or(7448),
        )),
        // bind できない他の理由（権限など）は zenoh 側に任せる
        Err(_) => Ok(()),
    }
}

/// `.misa` のテキストを書き換える純関数 — 受動粘性（全可動関節）と、
/// 接地摩擦の **slide 成分**（接触 geom の `friction` 配列の 1 要素目）。
/// 返すのは `(text, 書き換えた関節数, 書き換えた接触面数)`。
///
/// 摩擦をここで当てるのには理由がある。`SimOptions::friction` は MJCF の
/// `<default><geom friction=…/></default>` にしか入らないのに、go2.misa の
/// 足 geom は `friction = [0.8, 0.02, 0.01]` を**明示**したうえ
/// `priority = 1` を持つ。MuJoCo では per-geom 値が `<default>` を上書きし、
/// priority 付きの geom が接触ペアの摩擦を単独で決めるので、`<default>` 経由の
/// 指定は**足には一切届かない**（指令 0.3 m/s の 8 s 走行で μ 0.1 と μ 0.8 の

/// 軌跡がビット単位で一致する、という形で出る）。torsional / rolling 成分は
/// .misa の値のまま残す（Python 参照プラントの `0.02 / 0.01` と同じ）。
fn rewrite_misa(
    text: &str,
    damping: f64,
    friction: Option<f64>,
    effort: Option<f64>,
) -> (String, usize, usize, usize) {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::with_capacity(text.len());
    let mut joints = 0usize;
    let mut contacts = 0usize;
    let mut efforts = 0usize;
    // go2.misa には `*_foot_fixed`（type = "fixed"、damping = 0）も damping の
    // 行を持つ。固定ジョイントに自由度は無いので書き換えても物理は変わらない
    // が、件数の表示が誤解を招くので可動関節だけを対象にする。ブロック内の
    // 並びは name → type → …→ damping なので、直近の type を見れば判る。
    let mut in_fixed = false;
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let t = line.trim_start();
        if t.starts_with("[[") {
            in_fixed = false;
        } else if t.starts_with("type") && t.contains('=') {
            in_fixed = t.contains("\"fixed\"");
        }
        let indent: String = line.chars().take_while(|c| c.is_whitespace()).collect();
        if !in_fixed && t.starts_with("damping") && line.contains('=') {
            out.push_str(&format!("{indent}damping = {damping}\n"));
            joints += 1;
        } else if effort.is_some() && !in_fixed && t.starts_with("effort") && line.contains('=') {
            // **学習側は全関節 23.5 N·m。** go2.misa は実機の定格そのままで
            // hip/thigh 23.7・calf 45.43 を持つので、calf だけ 2 倍近く強い。
            // 階段では追従誤差が 4 rad 規模まで出て**上限に当たる領域**に入るため、
            // ここが違うと同じ方策でも挙動が変わる。
            out.push_str(&format!("{indent}effort = {}\n", effort.unwrap()));
            efforts += 1;
        } else if friction.is_some() && t.starts_with("friction") && t.contains('[') {
            // 配列形だけが接触摩擦。関節の乾性摩擦はスカラ（`friction = 0.0`）
            // なので、`[` の有無で見分ける。
            let mu = friction.unwrap();
            if let Some(rest) = t.split_once('[').map(|(_, r)| r) {
                if rest.contains(']') {
                    // 1 行形: friction = [0.8, 0.02, 0.01]
                    let inner = rest.split(']').next().unwrap_or("");
                    let tail: Vec<&str> = inner.split(',').skip(1).collect();
                    out.push_str(&format!("{indent}friction = [{mu}"));
                    for x in tail {
                        out.push(',');
                        out.push_str(x);
                    }
                    out.push_str("]\n");
                    contacts += 1;
                } else {
                    // 複数行形: 次の非空行が slide 成分。
                    out.push_str(line);
                    out.push('\n');
                    i += 1;
                    while i < lines.len() && lines[i].trim().is_empty() {
                        out.push_str(lines[i]);
                        out.push('\n');
                        i += 1;
                    }
                    if i < lines.len() {
                        let vindent: String =
                            lines[i].chars().take_while(|c| c.is_whitespace()).collect();
                        let comma = if lines[i].trim_end().ends_with(',') { "," } else { "" };
                        out.push_str(&format!("{vindent}{mu}{comma}\n"));
                        contacts += 1;
                    }
                }
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
        i += 1;
    }
    (out, joints, contacts, efforts)
}

/// `--joint-damping` / `--friction` 用に書き換えた .misa の一時コピーを作る。
///
/// go2.misa の `damping = 2.0` は MuJoCo Menagerie の go2.xml
/// （`<joint damping="2" armature="0.01" frictionloss="0.2"/>`）由来で、
/// 数値安定性を優先した保守的な値。関節速度 10 rad/s で 20 N·m を食う計算に
/// なり、実機の Go2 が 2.5 m/s 以上出せる事実と両立しない。学習側（Isaac）は
/// 受動粘性ゼロで、V50/V100 は U(0,2) でランダム化して両端に耐えさせている。
/// ここを実機寄り（0.1〜0.5 程度）にすると sim でも高速側が出る。
fn misa_with_overrides(
    misa_path: &str,
    damping: f64,
    friction: Option<f64>,
    effort: Option<f64>,
) -> Result<String, String> {
    let text =
        std::fs::read_to_string(misa_path).map_err(|e| format!("{misa_path} を読めません: {e}"))?;
    let (out, joints, contacts, efforts) = rewrite_misa(&text, damping, friction, effort);
    if joints == 0 {
        return Err(format!("{misa_path} に damping の行が見つかりません"));
    }
    if friction.is_some() && contacts == 0 {
        return Err(format!(
            "{misa_path} に接触 geom の friction 配列が見つかりません — \
             --friction は当てられません（このモデルでは無指定にしてください）"
        ));
    }
    if effort.is_some() && efforts == 0 {
        return Err(format!("{misa_path} に可動関節の effort 行が見つかりません"));
    }
    let tag = match (friction, effort) {
        (Some(mu), Some(e)) => format!("damp{damping}_mu{mu}_eff{e}"),
        (Some(mu), None) => format!("damp{damping}_mu{mu}"),
        (None, Some(e)) => format!("damp{damping}_eff{e}"),
        (None, None) => format!("damp{damping}"),
    };
    let stem = std::path::Path::new(misa_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    // **自分だけの名前へ書く。** 下の side と同じ理由で、共有の名前へ直に
    // 書くと並列実行で書きかけを隣のプロセスが読む。`std::fs::write` は
    // atomic ではないので、/tmp 側も「PID 付きで書いて rename」にする
    // （§108 の最初の掃引で 432 本中 4 本が
    //  `invalid string / collision_enabled = f` で落ちた）。
    let path = std::env::temp_dir().join(format!("{stem}_{tag}.misa"));
    let own = std::env::temp_dir().join(format!(".{stem}_{tag}.misa.{}", std::process::id()));
    std::fs::write(&own, out).map_err(|e| format!("一時 .misa を書けません: {e}"))?;
    let note = match friction {
        Some(mu) => format!(
            "受動粘性を {damping} N·m·s/rad（{joints} 関節）、\
             接地摩擦の slide 成分を {mu}（{contacts} 面）に差し替えました"
        ),
        None => format!("受動粘性を {damping} N·m·s/rad に差し替えました（{joints} 関節）"),
    };
    let note = match effort {
        Some(e) => format!("{note}、トルク上限を {e} N·m（{efforts} 関節）に統一しました"),
        None => note,
    };
    // メッシュは .misa からの相対パスで引かれるので、元と同じディレクトリに
    // 置けない場合は解決できない。そこで元ディレクトリに置き直す。
    //
    // **名前は内容で決まるので固定でよいが、置くのは atomic rename で行う。**
    // 同じ上書きで `policy --sim` を並列に回すと、書きかけのファイルを隣の
    // プロセスが読んで「missing field `schema`」で落ちる（6 本同時に回して
    // 実際に 1 本落ちた）。同じ内容を書くのだから、別名で書いて rename すれば
    // 読み手は常に完全なファイルだけを見る。
    let side = std::path::Path::new(misa_path)
        .parent()
        .map(|d| d.join(format!(".{stem}_{tag}.misa")));
    if let Some(side) = side {
        let staging = side.with_extension(format!("misa.{}", std::process::id()));
        if std::fs::copy(&own, &staging).is_ok() && std::fs::rename(&staging, &side).is_ok() {
            let _ = std::fs::remove_file(&own);
            eprintln!("policy-sim: {note}（{} を使用）", side.display());
            return Ok(side.to_string_lossy().into_owned());
        }
    }
    // side が使えないときだけ /tmp を使う。ここも rename で公開する。
    std::fs::rename(&own, &path).map_err(|e| format!("一時 .misa を置けません: {e}"))?;
    eprintln!("policy-sim: {note}");
    Ok(path.to_string_lossy().into_owned())
}

pub(crate) fn run(a: &Args) -> Result<(), String> {
    let mut ctl = Ctl::load(a)?;
    // 2 本目の方策（用途で切り替える）。契約が同じなので ONNX の差し替えだけ。
    let mut ctl_alt = match a.model_alt.as_deref() {
        Some(path) => {
            let mut alt = a.clone();
            alt.model = path.to_string();
            alt.model_alt = None;
            let c = Ctl::load(&alt)?;
            eprintln!("policy-sim: 2 本目 {path}（{}）", c.name());
            Some(c)
        }
        None => None,
    };
    let mut swapped = false;
    if a.hold {
        eprintln!(
            "policy-sim: --hold — 方策は走らせず既定姿勢を保持して観測だけ表示します"
        );
    }
    if a.suspend && a.stairs.is_some() {
        return Err(
            "--suspend と --stairs は同時に使えません（吊っている機体は段差に触れない）"
                .into(),
        );
    }
    // **斜めから入る治具は、走らせる前に幾何の余裕を言わせる**（§119 E.27 / E.28）。
    // 旋回も横も「治具の幅を測っていた」ので同じ失敗を 2 度している。
    // 試験の中だけに検査を置くと**走らせるときには働かない**（§119 D2.10 の
    // 「門は壊れたものが作られる場所にも要る」の対）ので、ここで印字する。
    // 0.15 m は Go2 の接地足の横の出（足幅 0.22 m の半分 + 足球 0.023 m 強）。
    if let Some(st) = a.stairs.as_ref() {
        if st.yaw_deg != 0.0 {
            let m = st.diagonal_margin_m(0.15);
            // **余裕は測りたい地物の長さではなく走行の長さで取る**（§119 E.30）。
            // 階段の上だけ見ていたので 3 水準すべて +4.1 m 以上で「正」と出て、
            // **±30° の 16 本のうち 14 本が天端の横の端で中止した**
            // （階段の系で |yl| 5.90〜6.07 対 半幅 6.00、正常終了の最大 5.70）。
            let travel = a.cmd0[0].abs() * a.duration.unwrap_or(0.0);
            let mr = st.run_margin_m(travel, 0.15);
            eprintln!(
                "policy-sim: 階段 向き {:.1}°（幅 {:.1} m・天端の幅 {:.1} m）\
                 / 階段の上の余裕 {:+.3} m / **走行 {:.1} m での余裕 {:+.3} m**{}\r",
                st.yaw_deg,
                st.width_m,
                st.top_width_m,
                m,
                travel,
                mr,
                if m < 0.0 {
                    " —— **階段の余裕が負です。登り切る前に横から出るので、治具が幅を測ります**"
                } else if travel > 0.0 && mr < 0.0 {
                    " —— **走行の余裕が負です。登り切った後に天端の横の端に届くので、治具が幅を測ります**"
                } else {
                    ""
                }
            );
        } else if st.top_width_m != st.width_m {
            eprintln!(
                "policy-sim: 階段 幅 {:.1} m・**天端の幅 {:.1} m**（別指定）\r",
                st.width_m, st.top_width_m
            );
        }
    }
    check_contract_flags(a, &ctl)?;
    // Pure / GRU 契約は 0.30 m のしゃがみ姿勢で学習されている
    // （doc/mit_pure.md、doc/gru_deploy.md）。
    let body_height = a.cfg.body_height.unwrap_or(if ctl.is_crouch_contract() {
        0.30
    } else {
        0.40
    });
    // 吊るときは胴体を床から離した位置で生成して、そこへ溶接する。
    let spawn_height = if a.suspend {
        SUSPEND_HEIGHT_M
    } else {
        body_height
    };
    eprintln!(
        "policy-sim: {}（契約: {}、stride {:.2}/{:.2}, height {:.2} m）を {} で回します",
        a.model,
        ctl.name(),
        a.cfg.stride_gain,
        a.cfg.yaw_stride_gain.unwrap_or(a.cfg.stride_gain),
        body_height,
        a.misa,
    );

    // 既定姿勢（ik(trajectory(0,0))）から物理を始める — Python の
    // strict-flat と同じ。base は歩行高さに置き、足球（半径 0.023 m）が
    // ちょうど接地する。
    let axes = go2_axes()?;
    let default_isaac = ctl.default_pose_isaac();
    let home: Vec<(String, f64)> = axes
        .axes()
        .iter()
        .enumerate()
        .map(|(i, ax)| (ax.name.clone(), default_isaac[misa_to_isaac(i)]))
        .collect();
    // go2.misa の damping = 2.0 は MuJoCo Menagerie 由来で、**Unitree 公式の
    // MuJoCo モデル（unitree_mujoco の unitree_robots/go2/go2.xml）は 0.1**。
    // armature 0.01 / frictionloss 0.2 / ctrlrange 23.7・45.43 / cone elliptic /
    // impratio 100 は両者一致で、damping だけが 20 倍違う。学習側（Isaac）も
    // 受動粘性ゼロなので、既定はメーカー値に寄せる。Menagerie の保守値で
    // 頑健性を見たいときは --joint-damping 2.0。
    let damping = a.joint_damping.unwrap_or(DEFAULT_JOINT_DAMPING);
    let misa_path = misa_with_overrides(&a.misa, damping, a.friction, a.effort_limit)?;
    let opts = SimOptions {
        misa_path: misa_path.clone(),
        control_period_s: CONTROL_DT,
        timestep_s: Some(CONTROL_DT),
        // Impedance 指令が毎周期 kp/kd を運ぶので、ここの既定はランプ前の
        // 保持にしか使われない。名目ゲインにしておく。
        actuator_kp: ctl.initial_gains().0,
        actuator_kv: ctl.initial_gains().1,
        // 関節の種類ごとのゲイン。Go2 の MIT モードは 12 関節すべて同じ
        // Kp/Kd なので使わない（契約側が毎周期 impedance で運ぶ）。
        actuator_kp_by_kind: None,
        actuator_kv_by_kind: None,
        torque_scale: 1.0,
        velocity_kv: 20.0,
        base_height_m: spawn_height,
        home,
        // 接触モデルは Python の参照プラント（go2-gait-runner の go2.xml、
        // `<option cone="elliptic" impratio="100"/>` と足 geom の
        // friction="0.8 0.02 0.01"）に合わせる。既定の pyramidal /
        // impratio=1 では**接地足が荷重の下で滑る**（misa-plant-mujoco 自身の
        // SimOptions::impratio のコメントどおり）。実測では cmd 0.7 で横に
        // 4.5 m 流れ、脚オドメトリが真値の 1/3 しか出ず（滑りの分だけ足が
        // 空回りする）、1.0 では 1〜3 s で転倒していた。粘性を 0.1 まで
        // 下げても直らなかったので、原因は粘性ではなく接触側。
        // これは `<default><geom friction=…/>` にしか入らない — 明示の
        // friction を持つ geom（go2.misa の足、しかも priority = 1）には
        // 届かないので、足の分は misa_with_overrides が .misa 側で当てる。
        // ここは friction を書いていない geom のための既定値。
        friction: Some(a.friction.map_or([0.8, 0.02, 0.01], |mu| [mu, 0.02, 0.01])),
        impratio: Some(a.impratio.unwrap_or(100.0)),
        cone: Some(a.cone.clone().unwrap_or_else(|| "elliptic".into())),
        contact_threshold_n: 5.0,
        feet: ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        root_link: "base".into(),
        // 階段。**接地摩擦も go2_rl のハーネスに合わせること**
        // （あちらは --foot-friction 0.8 で測っている）。既定のままだと
        // 段鼻で滑って Python 側の数字と比べられない。
        extra_worldbody_xml: if a.suspend {
            Some(suspend_mjcf("base"))
        } else {
            a.stairs.as_ref().map(|s| s.to_mjcf())
        },
    };
    let mut plant = MujocoPlant::new(axes, &opts)?;

    // **動画** —— `render` feature でビルドした実行ファイルだけが撮れる。
    // **無い側で黙って飛ばさない**（§119 E.6: 「走らせたものが、作ったもの
    // ではなかった」は出力の行が消えるだけで終了コード 0 だった。
    // feature で分かれる旗は、無い側で必ず鳴らす）。
    #[cfg(not(feature = "render"))]
    if a.video_dir.is_some() {
        return Err("--video-dir にはこの実行ファイルに render feature が要ります                     （cargo build --release --features sim,render                     --target-dir target/render）"
            .into());
    }
    #[cfg(feature = "render")]
    let mut video_next_at = 0.0f64;
    #[cfg(feature = "render")]
    if let Some(dir) = a.video_dir.as_deref() {
        let (w, h) = a.video_size;
        let (az, el, dist, lz) = a.video_cam;
        plant.start_recording(&misa_plant_mujoco::RenderOptions {
            outdir: dir.to_string(),
            width: w,
            height: h,
            azimuth: az,
            elevation: el,
            distance: dist,
            look_z: lz,
            look_xy: a.video_fixed.unwrap_or([0.0, 0.0]),
            fixed: a.video_fixed.is_some(),
        })?;
        eprintln!(
            "policy-sim: 録画 {dir}（{w}x{h}・{:.0} fps・方位 {az:.0}° 仰角 {el:.0}°              距離 {dist:.1} m・カメラ {}）\r",
            a.video_fps,
            if a.video_fixed.is_some() { "固定" } else { "追従" }
        );
    }
    let mut obs = Observation::empty(12, 4);
    let mut cmd_out = Command::idle(12);

    // articara へのライブ配信。--viz-endpoint は**待ち受け**なので、ポートが
    // 空いていることを先に確かめる（zenoh の失敗メッセージは長くて原因と
    // 対処が読み取りにくい）。
    if a.viz {
        if let Some(ep) = a.viz_endpoint.as_deref() {
            check_viz_port(ep)?;
        }
    }
    let mut publisher = if a.viz {
        let cfg = viz::VizConfig {
            enabled: true,
            endpoint: a.viz_endpoint.clone(),
            rate_hz: a.viz_rate_hz,
            ..viz::VizConfig::default()
        };
        let p = viz::Publisher::new(&cfg)?;
        eprintln!(
            "policy-sim: viz を {} / {} へ配信します（{} Hz）",
            viz::VizConfig::default().key_planned,
            viz::VizConfig::default().key_measured,
            a.viz_rate_hz
        );
        Some(p)
    } else {
        None
    };

    // 最初の 1 tick は指令 Idle（その場保持）で回して観測を得る。
    plant.exchange(&cmd_out, &mut obs)?;

    // **吊り拘束が本当に効いているかを実測で確かめる。** XML の差し込み
    // 位置に頼った仕掛けなので、拘束が入らなかったのを黙って見逃すと
    // 「床に落ちた機体で手順 4 を予行した」ことになる（`--hold` を sim 側で
    // 黙って無視していたのと同じ型の失敗）。0.2 s 脱力で保持して、胴体が
    // 動かないことと足が床から離れていることを見る。
    if a.suspend {
        // **確認は脱力ではなく姿勢保持で回す。** 脱力で回すと脚が垂れ、
        // 本番ループの PD がそれを引き戻す過渡が吊り診断に混ざる
        // （初回は hip の |dq| が 3.4 rad/s、ずれが 0.26 rad に見えた —
        //   どちらも「吊り拘束の確認の副作用」で、方策とも実機とも無関係）。
        let hold = ctl.hold();
        let mut hold_cmd = Command::idle(12);
        for i in 0..12 {
            let isaac = misa_to_isaac(i);
            let ax = hold_cmd.get_mut(AxisId::new(i as u16)).unwrap();
            ax.mode = ControlMode::Impedance;
            ax.position_rad = hold.q_des_isaac[isaac];
            ax.velocity_rad_s = 0.0;
            ax.kp_nm_per_rad = hold.kp_isaac[isaac];
            ax.kd_nm_s_per_rad = hold.kd_isaac[isaac];
            ax.torque_ff_nm = 0.0;
        }
        for _ in 0..(0.5 / CONTROL_DT) as u64 {
            plant.exchange(&hold_cmd, &mut obs)?;
        }
        let z = plant.base_position().map(|b| b[2]).unwrap_or(0.0);
        if (z - spawn_height).abs() > 0.01 {
            return Err(format!(
                "吊り拘束が効いていません（胴体が {spawn_height:.3} m から {z:.3} m へ動いた）\
                 — misa-plant-mujoco の extra_worldbody_xml の差し込み位置が\
                 変わった可能性があります"
            ));
        }
        let lowest = plant
            .foot_positions()
            .iter()
            .filter_map(|p| p.map(|p| p[2]))
            .fold(f64::INFINITY, f64::min);
        if lowest < 0.02 {
            return Err(format!(
                "足が床に届いています（最低点 {lowest:.3} m）— 吊り高さが足りません"
            ));
        }
        eprintln!(
            "policy-sim: --suspend — 胴体を {spawn_height:.2} m で世界へ溶接しました\
             （保持姿勢での足の最低点 {lowest:.3} m）"
        );
    }

    // go2.misa は粘性ダンピング 2.0 の**悲観**プラント。ここで出せる速度は
    // 実機よりかなり低く（実測: Pure 契約は vx 0.7 まで歩き、0.8 で転倒）、
    // テレオペで W を押し続けると学習域の上限まで上がって転ぶ。--vx-max
    // 指定が無ければ、この sim では安全側に抑える（実機側は抑えない）。
    // 粘性を実機寄りに下げてあるなら、悲観プラント向けの上限は要らない。
    let lowered_damping = damping < 1.0;
    let vx_max = a.vx_max.or_else(|| {
        let trained = ctl.trained_vx_max();
        (!lowered_damping && trained > SIM_SAFE_VX_MAX).then(|| {
            eprintln!(
                "policy-sim: この sim（go2.misa、粘性 2.0 の悲観プラント）では \
                 |vx| を {SIM_SAFE_VX_MAX:.2} に抑えます（学習域は {trained:.2}）。"
            );
            eprintln!("policy-sim: 解除・変更は --vx-max VALUE。実機側では抑えません。");
            SIM_SAFE_VX_MAX
        })
    });
    let clamp = cmd_clamp(&ctl, vx_max);
    let cmd = Arc::new(Mutex::new(clamp(a.cmd0)));
    let quit = Arc::new(AtomicBool::new(false));
    let swap_req = Arc::new(AtomicBool::new(false));
    let kb = if a.keyboard {
        Some(spawn_keyboard(
            cmd.clone(),
            quit.clone(),
            clamp.clone(),
            swap_req.clone(),
        )?)
    } else {
        None
    };

    ctl.reset();
    let mut odom = LegOdometry::new_with_planar_slip_calibration(a.odom_calibrated);
    // 吊り診断（手順 4・5）。実機側と同じ関数なので数字がそのまま比べられる。
    // 接地したままでも同じ診断を取れるようにする（起動の蹴りが吊り特有か
    // 方策そのものかを切り分けるため）。既定は静か。
    let trace_legs = std::env::var("GO2_TRACE_LEGS").ok().as_deref() == Some("1");
    let mut susp = (a.suspend || trace_legs).then(|| {
        let mut default_go2 = [0.0f64; 12];
        for i in 0..12 {
            default_go2[ISAAC_TO_GO2[i]] = default_isaac[i];
        }
        crate::suspend::SuspendReport::new(default_go2)
    });
    let (mut stance_n_sum, mut contact_none_sum, mut stance_ticks) = (0u64, 0u64, 0u64);
    let mut fk_checked = false;
    // 脚オドメトリの診断（FK 照合・恒等式の突き合わせ）。既定は静か。
    let trace_odom = std::env::var_os("GO2_TRACE_ODOM").is_some();
    // 追従の窓を毎窓印字する（§119 E.15 の枝 D）。既定は静か。
    let trace_track = std::env::var("GO2_TRACE_TRACK").ok().as_deref() == Some("1");
    let mut stance_dbg = [true; 4];
    let (mut slip_sum, mut slip_x_sum, mut slip_n) = (0.0f64, 0.0f64, 0u64);
    if a.odom_calibrated {
        eprintln!("policy-sim: 接地脚の速度依存滑り補正を有効化しました");
    }
    let truth_vel = std::env::var("GO2_SIM_TRUTH_VEL").ok().as_deref() == Some("1");
    if truth_vel {
        eprintln!(
            "policy-sim: GO2_SIM_TRUTH_VEL=1 — 体速度入力に MuJoCo の真値を使います（診断用）"
        );
    }
    // 学習側と同じレートで指令を立ち上げる（--cmd-accel 0 で無効）。
    let mut cmd_applied = [0.0f64; 3];
    let mut dither = Dither::new(a.odom_dither_seed);
    let mut servo = a.heading_hold.map(|(kp, ki)| HeadingServo::new(kp, ki));
    if let Some(sv) = &servo {
        eprintln!(
            "policy-sim: 方位保持 ON（KP {:.2} KI {:.2}、補正 ±{:.2} rad/s、直進指令のみ）",
            sv.kp, sv.ki, sv.clip
        );
    }
    let mut held: PolicyTick = ctl.hold();
    let mut faults: u32 = 0;
    let mut fell: Option<String> = None;
    let wall_start = Instant::now();
    let mut status = Instant::now();
    // 追従の要約（planned と measured の差の最大）
    let mut track_err_max = 0.0f64;
    let mut vx_sum = 0.0f64;
    let mut vy_sum = 0.0f64;
    let mut vx_n = 0u64;
    let mut vx_fed_sum = 0.0f64;
    let mut vy_fed_sum = 0.0f64;
    let mut fed_n = 0u64;
    let mut vx_world_sum = 0.0f64;
    let mut vy_world_sum = 0.0f64;
    let mut vx_truth_sum = 0.0f64;
    let mut vy_truth_sum = 0.0f64;
    let mut wz_truth_sum = 0.0f64;
    let mut candidate_sum = [[0.0f64; 3]; 4];
    let mut candidate_n = [0u64; 4];
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut roll_abs_max = 0.0f64;
    let mut pitch_abs_max = 0.0f64;
    // **実機と同じ量で傾きを見る**（§119 E.11b、2026-11-21 に追加）。
    //
    // `policy.rs` の `--tilt-abort` は `acos(-projected_gravity_b[2])` =
    // **胴体 z 軸と鉛直の角**で、roll と pitch を**合成した 1 つの量**。
    // 一方この sim の転倒判定（`FALL_TILT_RAD`）は `|roll|` と `|pitch|` を
    // **別々に**見る。**同じ走行でも先に鳴る量が違う**ので、
    // 「|pitch| が 65° を越えない」から「`--tilt-abort 65` が鳴らない」は
    // 導けない（手順書の余裕の見積りがここで危険側に外れていた）。
    //
    // **`--tilt-abort` は 2026-11-21 まで sim の経路で黙って無視されていた。**
    // 手順書は段差の命令に入れ、理由まで書いているのに、基準値を測った
    // 経路では効いていなかった（§119 E.10）。
    let mut tilt_abs_max = 0.0f64;
    let tilt_abort_rad = a.tilt_abort_deg * std::f64::consts::PI / 180.0;
    // 登坂の進捗。go2_rl の sim2sim と**同じ物差し**
    // （胴体の真下にある地形の最高高さ。姿勢が 45° 以上寝ている間は数えない）。
    let mut max_terrain_under = 0.0f64;
    // 同じ量をゲート無しでも取る。段が急になるほど姿勢ゲートが効くので、
    // 「登れていない」のか「寝ていて数えてもらえない」のかを切り分ける（§110）。
    let mut max_terrain_raw = 0.0f64;

    // ── 接地と追従の見張り（§119 E.15 で `policy.rs` から移した）──
    //
    // **なぜ sim にも要るか**: 実機の 2 つの見張り（§119 E.4 / E.5）は
    // `go2-fake-robot` の上でしか動かしたことがなく、**あれには物理が無い**。
    // 歩いている・登っている機体で誤爆しないかは、sim でしか測れない
    // （実機はまだ繋いでいない）。
    //
    // **移植で変わる点を宣言する**（§119 E.15 の事前登録）:
    // - 接地の量は**プラントの接地フラグ**（接触力の大きさ > 5 N、
    //   `SimOptions::contact_threshold_n`）。実機は LowState の**生の足裏力**
    //   > 20 N（`CONTACT_THRESHOLD`）。**しきい値は移植できていない** ——
    //   sim は `Option<bool>` しか出さないので、ここで測れるのは**論理**
    //   （掛け金・事象の数え方・連続の長さ）だけ。
    // - 窓は **sim 時刻**で切る。実機は `Instant::now()` だが、sim は既定で
    //   実時間を待たない（約 10 倍速で回る）ので、実時間で切ると窓が
    //   1/10 の長さになって**同じ名前の別物**になる。
    // - 鳴っても**中断しない**（実機と同じ。行動の選択は運転者）。
    // 状態機械は `watchers.rs` に 1 本だけある（§119 E.19）。ここで違うのは
    // **入力**（プラントの接地フラグ = 接触力の大きさ > 5 N。実機は生の
    // 足裏力 > 20 N）と、**窓の時計**（sim 時刻 `t`。実機は実時間）。
    let mut ncw = ContactWatch::new(a.no_contact_warn_ms, CONTROL_DT);
    let mut trw = TrackWatch::new(TRACK_DES_MIN_RAD, TRACK_MEAS_MAX_RAD);
    let mut tr_next = a.track_win_s.max(1e-3);
    // 接地フラグの内訳（枝 F が要求する。`Some(true)` / `Some(false)` / `None`）。
    let mut ct_counts = [0u64; 3];
    // 故障の注入（sim 専用）。`lowcmd` はこの箱に指令を凍結する。
    let mut frozen_cmd: Option<([f64; 12], [f64; 12], [f64; 12], [f64; 12])> = None;
    let mut frozen_echo: Option<([f64; 12], [f64; 12])> = None;
    if let Some((kind, at)) = a.sim_fault {
        eprintln!(
            "policy-sim: **故障を注入します** {:?} @ {at:.2} s —— \
             これは sim 専用の注入で、実機の経路には入らない（§119 E.15）",
            kind
        );
    }

    let mut k: u64 = 0;
    while !quit.load(Ordering::Relaxed) {
        let t = k as f64 * CONTROL_DT;
        if let Some(d) = a.duration {
            if t >= d {
                break;
            }
        }
        let cmd_target = *cmd.lock().unwrap();

        // ── 観測 → ObsInput（実機は LowState から、ここは Observation から）──
        let imu = obs.imu.ok_or("MuJoCo が IMU を返しません")?;
        let quat = quat_from_rpy(imu.rpy_rad);
        let mut inp = ObsInput::default();
        inp.quat_wxyz = quat;
        inp.gyro_rad_s = imu.gyro_rad_s;
        inp.accel_m_s2 = imu.accel_m_s2;
        for i in 0..12 {
            let st = &obs.axes()[i];
            inp.joint_q_go2[MISA_TO_GO2[i]] = st.position_rad;
            inp.joint_dq_go2[MISA_TO_GO2[i]] = st.velocity_rad_s;
        }
        // 故障の注入 `echo`: **状態の echo を凍結する**（§119 E.15 の枝 D）。
        // `go2-fake-robot --freeze` と同じ見え方 —— 線は生きていて
        // LowState も来るのに、関節の実測が変わらない。物理はそのまま回る
        // ので、方策は「動いていない機体」を見続けて指令を出し続ける。
        if let Some((SimFault::Echo, at)) = a.sim_fault {
            if t >= at {
                let fz = frozen_echo.get_or_insert_with(|| {
                    eprintln!(
                        "policy-sim: 注入: t={t:.2}s から**関節の実測を凍結**します\
                         （状態の echo が凍った状態。物理はそのまま回る）"
                    );
                    (inp.joint_q_go2, inp.joint_dq_go2)
                });
                inp.joint_q_go2 = fz.0;
                inp.joint_dq_go2 = fz.1;
            }
        }
        let mut q_isaac_meas = [0.0f64; 12];
        for g in 0..12 {
            q_isaac_meas[GO2_TO_ISAAC[g]] = inp.joint_q_go2[g];
        }

        // 転倒判定（シムなので即終了でよい）。
        let base = plant.base_position().unwrap_or([0.0, 0.0, body_height]);
        z_min = z_min.min(base[2]);
        z_max = z_max.max(base[2]);
        roll_abs_max = roll_abs_max.max(imu.rpy_rad[0].abs());
        pitch_abs_max = pitch_abs_max.max(imu.rpy_rad[1].abs());
        // 投影重力の z 成分から傾き。sim2sim 側の
        // `acos(-projected_gravity_b[2]) < 45°` と同式で、**実機の
        // `--tilt-abort` と同じ量**。
        let g = misa_policy_runner::support::quat_rotate_inverse(
            &inp.quat_wxyz,
            [0.0, 0.0, -1.0],
        );
        let tilt = (-g[2]).clamp(-1.0, 1.0).acos();
        tilt_abs_max = tilt_abs_max.max(tilt);
        // **傾きの中止**（実機と同じ量・同じ線）。実機は `send_limp()` するが
        // sim には脱力の相手が無いので、記録して終える。
        if tilt > tilt_abort_rad {
            fell = Some(format!(
                "t={t:.2}s で傾き中止 {:.1}°（--tilt-abort {:.0}°、\
                 roll={:.0}° pitch={:.0}°）",
                tilt.to_degrees(),
                a.tilt_abort_deg,
                imu.rpy_rad[0].to_degrees(),
                imu.rpy_rad[1].to_degrees()
            ));
            break;
        }
        if let Some(st) = a.stairs.as_ref() {
            let h = st.height_at(base[0], base[1]);
            max_terrain_raw = max_terrain_raw.max(h);
            if tilt < std::f64::consts::FRAC_PI_4 {
                max_terrain_under = max_terrain_under.max(h);
            }
        }
        if base[2] < FALL_HEIGHT_M
            || imu.rpy_rad[0].abs() > FALL_TILT_RAD
            || imu.rpy_rad[1].abs() > FALL_TILT_RAD
        {
            fell = Some(format!(
                "t={t:.2}s で転倒（z={:.2} m, roll={:.0}°, pitch={:.0}°）",
                base[2],
                imu.rpy_rad[0].to_degrees(),
                imu.rpy_rad[1].to_degrees()
            ));
            break;
        }

        // 脚オドメトリ（実機と同じ経路）。
        // Natural は計画 swing、Pure は計画が無いので接地センサを使う。
        let mut stance = match ctl.swing() {
            Some(sw) => [!sw[0], !sw[1], !sw[2], !sw[3]],
            None => {
                // プラントの接地フラグ。**接触力の大きさ**で切られている
                // （misa-plant-mujoco → articara
                // `contact_force_magnitude_per_foot`）。世界系 z 成分で切って
                // いた頃は階段で接地を取りこぼし、脚オドメトリの偏りが
                // −0.72 m/s になって方策が分布外へ出ていた。詳細は
                // `src/stairs.rs` の冒頭。
                core::array::from_fn(|l| obs.contacts.get(l).copied().flatten().unwrap_or(true))
            }
        };
        // **接地の見張り**（§119 E.4、E.15 で sim へ移した）。`stance` ではなく
        // **プラントの接地フラグそのもの**を見る —— 歩容計画を持つ契約は
        // `ctl.swing()` から接地マスクを作るので、センサが死んでいても
        // `stance` には出ない。壊れているのはセンサ。
        //
        // 実機との違い: ここは接触力の**大きさ 5 N** で切られた `Option<bool>`
        // で、実機は**生の足裏力 20 N**。**しきい値は移植できていない。**
        let mut contacts_now: [Option<bool>; 4] =
            core::array::from_fn(|l| obs.contacts.get(l).copied().flatten());
        // 故障の注入: 足裏力センサの死（§119 E.4 の実物）。**見張りと
        // 脚オドメトリの両方**に効かせる —— 実物でも両方が同時に壊れる
        // （盲目契約は接地マスクを足裏力から作るので、観測 48 の胴体速度が
        // 恒等的に 0 になる）。
        if let Some((SimFault::Contacts, at)) = a.sim_fault {
            if t >= at {
                contacts_now = [Some(false); 4];
                stance = [false; 4];
            }
        }
        for c in contacts_now.iter() {
            ct_counts[match c {
                Some(true) => 0,
                Some(false) => 1,
                None => 2,
            }] += 1;
        }
        {
            let none_down = contacts_now.iter().all(|c| *c != Some(true));
            if let Some(ms) = ncw.tick(none_down) {
                eprintln!(
                    "policy-sim: **4 脚とも非接地が {ms:.0} ms 続いています**（t={t:.2}s、\
                     接地フラグ {contacts_now:?}）"
                );
                eprintln!(
                    "policy-sim:   **脚オドメトリは恒等的に 0 を出し、観測の胴体速度が\
                     ずっと 0 になる**（§119 E.4）。中断はしない"
                );
            }
        }
        // **解析 FK をプラントの実物と突き合わせる（1 度だけ）。**
        // 脚オドメトリは −R(ω×p + J q̇) で、`p` は解析 FK が返す胴体系の足位置。
        // `p` がずれていると `ω × p` の項がずれ、**姿勢が寝ない平地では小さく、
        // 角速度が大きい階段で爆発する**（2026-09-27 の症状と合う）。
        if trace_odom && !fk_checked {
            fk_checked = true;
            let mut q_isaac = [0.0f64; 12];
            for g in 0..12 {
                q_isaac[misa_policy_runner::go2::GO2_TO_ISAAC[g]] = inp.joint_q_go2[g];
            }
            let feet_fk = misa_policy_runner::natural::fk(&q_isaac);
            let base_w = plant.sim().body_world_position("base").unwrap_or([0.0; 3]);
            for (l, name) in ["FL_foot", "FR_foot", "RL_foot", "RR_foot"].iter().enumerate() {
                if let Some(pw) = plant.sim().body_world_position(name) {
                    let rel_w = [pw[0] - base_w[0], pw[1] - base_w[1], pw[2] - base_w[2]];
                    let rel_b = misa_policy_runner::support::quat_rotate_inverse(&inp.quat_wxyz, rel_w);
                    let d = [
                        feet_fk[l][0] - rel_b[0],
                        feet_fk[l][1] - rel_b[1],
                        feet_fk[l][2] - rel_b[2],
                    ];
                    eprintln!(
                        "policy-sim: FK照合 {name}: 解析=({:+.4},{:+.4},{:+.4}) 実物=({:+.4},{:+.4},{:+.4}) 差=({:+.4},{:+.4},{:+.4}) |差|={:.4} m",
                        feet_fk[l][0], feet_fk[l][1], feet_fk[l][2],
                        rel_b[0], rel_b[1], rel_b[2],
                        d[0], d[1], d[2],
                        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                    );
                }
            }
        }
        // **恒等式の両辺を突き合わせる（歩行中に数点）。**
        // 脚オドメトリの候補は −R(ω×p + J q̇)。剛体関係から
        // これは v_base_w − v_foot_w に等しい。等しくなければ運動学（J）の
        // 実装が違い、等しいのに推定が外れるなら**接地足が実際に動いている**
        // （滑り・段鼻でのピボット）＝プラントの物理の差になる。
        if trace_odom && k % 500 == 0 && (1000..=7000).contains(&k) {
            let mut q_isaac = [0.0f64; 12];
            let mut dq_isaac = [0.0f64; 12];
            for g in 0..12 {
                q_isaac[misa_policy_runner::go2::GO2_TO_ISAAC[g]] = inp.joint_q_go2[g];
                dq_isaac[misa_policy_runner::go2::GO2_TO_ISAAC[g]] = inp.joint_dq_go2[g];
            }
            let feet_fk = misa_policy_runner::natural::fk(&q_isaac);
            let vb = plant.sim().body_world_linear_velocity("base").unwrap_or([0.0; 3]);
            for (l, name) in ["FL_foot", "FR_foot", "RL_foot", "RR_foot"].iter().enumerate() {
                if !stance_dbg[l] {
                    continue;
                }
                let vf = plant.sim().body_world_linear_velocity(name).unwrap_or([0.0; 3]);
                let j = misa_policy_runner::natural::leg_jacobian(&q_isaac, l);
                let dql = [dq_isaac[l], dq_isaac[4 + l], dq_isaac[8 + l]];
                let jqd = [
                    j[0][0] * dql[0] + j[0][1] * dql[1] + j[0][2] * dql[2],
                    j[1][0] * dql[0] + j[1][1] * dql[1] + j[1][2] * dql[2],
                    j[2][0] * dql[0] + j[2][1] * dql[1] + j[2][2] * dql[2],
                ];
                let p = feet_fk[l];
                let g = inp.gyro_rad_s;
                let wxp = [
                    g[1] * p[2] - g[2] * p[1],
                    g[2] * p[0] - g[0] * p[2],
                    g[0] * p[1] - g[1] * p[0],
                ];
                // 左辺: 解析の足速度（胴体系）
                let lhs = [jqd[0] + wxp[0], jqd[1] + wxp[1], jqd[2] + wxp[2]];
                // 右辺: 実物の足速度 − 胴体速度（世界系）を胴体系へ
                let rel_w = [vf[0] - vb[0], vf[1] - vb[1], vf[2] - vb[2]];
                let rhs = misa_policy_runner::support::quat_rotate_inverse(&inp.quat_wxyz, rel_w);
                eprintln!(
                    "policy-sim: 恒等式 t={:.2} {name}: 解析(ω×p+Jq̇)=({:+.3},{:+.3},{:+.3}) 実物=({:+.3},{:+.3},{:+.3}) | 接地足の世界速度 |v_foot|={:.3} m/s",
                    k as f64 * CONTROL_DT,
                    lhs[0], lhs[1], lhs[2], rhs[0], rhs[1], rhs[2],
                    (vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2]).sqrt()
                );
            }
        }
        // **接地判定の質を数える。** 盲目契約は計画 swing を持たないので
        // プラントの接触センサに頼るが、取れない足は `unwrap_or(true)` で
        // 接地扱いになる。遊脚を接地と数えると脚オドメトリの符号が反転しうる
        // （2026-09-27: 階段で推定 −0.297 対 真値 +0.419）。
        stance_dbg = stance;
        // **接地と判定された足が世界系でどれだけ動いているか。**
        // 脚オドメトリは「接地足は止まっている」を前提に v_base を出すので、
        // ここが大きいぶんがそのまま推定の偏りになる。
        for (l, name) in ["FL_foot", "FR_foot", "RL_foot", "RR_foot"].iter().enumerate() {
            if stance[l] {
                if let Some(vf) = plant.sim().body_world_linear_velocity(name) {
                    slip_sum += (vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2]).sqrt();
                    slip_x_sum += vf[0];
                    slip_n += 1;
                }
            }
        }
        stance_n_sum += stance.iter().filter(|s| **s).count() as u64;
        contact_none_sum += obs.contacts.iter().take(4).filter(|c| c.is_none()).count() as u64;
        stance_ticks += 1;
        odom.update(
            &inp.quat_wxyz,
            inp.gyro_rad_s,
            &inp.joint_q_go2,
            &inp.joint_dq_go2,
            stance,
            CONTROL_DT,
        );
        if let Some(r) = susp.as_mut() {
            r.update(&inp.joint_q_go2, &inp.joint_dq_go2, CONTROL_DT);
        }

        // ── 50 Hz: 推論 ──
        // `--hold` のときは推論を回さず保持する。実機の手順 3（観測の符号を
        // 確かめる姿勢保持）を sim で予行できるようにするため。
        // **以前は sim 側でこのフラグを黙って無視していた**ので、
        // 「手順 3 を sim で通した」つもりで何も通っていなかった。
        if !a.hold && k % DECIMATION == 0 {
            // Pure76 は体速度推定を**入力**に使う。実機は脚オドメトリしか
            // 無いが、学習時の入力は真値（Isaac の base_lin_vel）だった。
            // GO2_SIM_TRUTH_VEL=1 で MuJoCo の真値に差し替えて、推定誤差が
            // 効いているのかを切り分けられるようにしておく。
            let vel_world = if truth_vel {
                plant
                    .sim()
                    .body_world_linear_velocity("base")
                    .unwrap_or(odom.vel_world())
            } else {
                odom.vel_world()
            };
            // 実機ループと同じ注入点・同じ生成器（§104/§106）。
            let vel_body = dither.apply(
                a.odom_dither,
                world_to_body(&inp.quat_wxyz, vel_world),
            );
            let servo_target = match servo.as_mut() {
                Some(sv) => sv.apply(
                    yaw_from_quat_wxyz(&inp.quat_wxyz),
                    cmd_target,
                    CONTROL_DT * DECIMATION as f64,
                ),
                None => cmd_target,
            };
            cmd_applied = rate_limit_cmd(
                cmd_applied,
                servo_target,
                a.cmd_accel,
                a.cmd_yaw_accel,
                CONTROL_DT * DECIMATION as f64,
            );
            // **指定時刻で 2 本目へ入れ替える**（切り替えの滑らかさの計測用）。
            // 出ていく方の last_action と保持関節目標を引き継ぐので、
            // 観測と出力が切り替えの瞬間に連続になる。
            // `m` キーでも入れ替える（実機と同じ口。--swap-at は時刻指定の計測用）。
            if swap_req.swap(false, Ordering::Relaxed) {
                match ctl_alt.as_mut() {
                    Some(alt) => {
                        crate::policy::hand_over(&ctl, alt)?;
                        std::mem::swap(&mut ctl, alt);
                        eprintln!("policy-sim: 方策を入れ替えました -> {}\r", ctl.name());
                    }
                    None => eprintln!(
                        "policy-sim: 2 本目が指定されていません（--model-alt PATH で渡す）\r"
                    ),
                }
            }
            if !swapped {
                if let (Some(t_swap), Some(alt)) = (a.swap_at_s, ctl_alt.as_mut()) {
                    if k as f64 * CONTROL_DT >= t_swap {
                        crate::policy::hand_over(&ctl, alt)?;
                        std::mem::swap(&mut ctl, alt);
                        swapped = true;
                        eprintln!(
                            "policy-sim: t={:.2}s 方策を入れ替えました -> {}\r",
                            k as f64 * CONTROL_DT,
                            ctl.name()
                        );
                    }
                }
            }
            match ctl.tick(&inp, cmd_applied, vel_body) {
                Ok(tk) => {
                    if !tk.anomalies.is_empty() {
                        faults += 1;
                        eprintln!("policy-sim: 観測異常 {:?}\r", tk.anomalies);
                    } else {
                        faults = 0;
                    }
                    held = tk;
                }
                Err(e) => {
                    faults += 1;
                    eprintln!("policy-sim: 推論失敗（保持）: {e}\r");
                    held = ctl.hold();
                }
            }
            if faults >= 10 {
                fell = Some("異常が連続したため中断".into());
                break;
            }
        }

        // ── 毎周期: τ_ff + Impedance 指令 ──
        let base_state = misa_policy_runner::BaseState {
            quat_wxyz: inp.quat_wxyz,
            vel_world: odom.vel_world(),
            gyro_rad_s: inp.gyro_rad_s,
            height_m: odom.height_m(),
        };
        let tau_isaac = ctl.support_torque(&base_state, cmd_applied, &q_isaac_meas);
        // DCMotor のトルク-速度カーブは τ_ff にだけかける。学習時（Isaac）と
        // Python 側 sim2sim は PD と τ_ff の**合計**にかけるので厳密には形が
        // 違うが、PD を自分で計算して合計をクリップし純トルク指令で送る版を
        // 実装して比べたところ、軌跡が小数 3 桁まで一致した（cmd 0.6、15 s）。
        // この速度域では合計が平坦部（±23.7 / 45.43）に収まりカーブが効かない
        // ためで、分岐を残す価値が無かったので Impedance 一本に戻している。
        // 送る指令（isaac 順）。故障の注入 `lowcmd` はここを凍結する ——
        // **見張りは方策の生きた `held.q_des_isaac` を見続ける**ので、
        // 「指令は動いているのに実測が動かない」という §119 E.5 の形になる。
        let mut send_q = held.q_des_isaac;
        let mut send_kp = held.kp_isaac;
        let mut send_kd = held.kd_isaac;
        let mut send_tau = [0.0f64; 12];
        for i in 0..12 {
            // `obs.axes()` は misa 順、`tau_isaac` は isaac 順。
            let isaac = misa_to_isaac(i);
            send_tau[isaac] = dc_motor_clip(
                tau_isaac[isaac],
                obs.axes()[i].velocity_rad_s,
                effort_limit_isaac(isaac),
            );
        }
        if let Some((SimFault::LowCmd, at)) = a.sim_fault {
            if t >= at {
                let fz = frozen_cmd.get_or_insert_with(|| {
                    eprintln!(
                        "policy-sim: 注入: t={t:.2}s から**プラントへ送る指令を凍結**します\
                         （機体が lowcmd を捨てた状態）"
                    );
                    (send_q, send_kp, send_kd, send_tau)
                });
                (send_q, send_kp, send_kd, send_tau) = *fz;
            }
        }
        for i in 0..12 {
            let isaac = misa_to_isaac(i);
            let ax = cmd_out.get_mut(AxisId::new(i as u16)).unwrap();
            ax.mode = ControlMode::Impedance;
            ax.position_rad = send_q[isaac];
            ax.velocity_rad_s = 0.0;
            ax.kp_nm_per_rad = send_kp[isaac];
            ax.kd_nm_s_per_rad = send_kd[isaac];
            ax.torque_ff_nm = send_tau[isaac];
        }

        // ── 追従の見張り（§119 E.5、E.15 で sim へ移した）: **誤差ではなく
        // 可動域の比**。窓は **sim 時刻**で切る（実機は実時間）。
        if a.track_win_s > 0.0 {
            trw.sample(&q_isaac_meas, &held.q_des_isaac);
            if t >= tr_next {
                let w = trw.close();
                let (rd, rm) = (w.rd, w.rm);
                // 枝 D の行動（§119 E.15）: **見張りが読む値そのものを毎窓印字する**。
                // `GO2_TRACE_TRACK=1` のときだけ。既定は静か。
                if trace_track {
                    eprintln!(
                        "policy-sim: [追従 窓] t={t:.2}s 指令の可動域 {rd:.3} rad / \
                         実測の可動域 {rm:.3} rad / 比 {:.3}（判定に数えるのは指令 > {TRACK_DES_MIN_RAD:.2}、\
                         鳴るのは実測 < {TRACK_MEAS_MAX_RAD:.2}）",
                        if rd > 0.0 { rm / rd } else { f64::NAN }
                    );
                }
                if w.first_warning {
                    eprintln!(
                        "policy-sim: **指令が機体に届いていません** — t={t:.2}s までの \
                         {:.1} s の窓で指令の可動域 {rd:.3} rad に対して実測の可動域が \
                         {rm:.3} rad（12 関節すべて）",
                        a.track_win_s
                    );
                }
                tr_next += a.track_win_s;
            }
        }
        plant.exchange(&cmd_out, &mut obs)?;

        // フレームは**時刻で刻む**（制御周期と動画のフレーム率は別物）。
        #[cfg(feature = "render")]
        if a.video_dir.is_some() && t >= video_next_at {
            plant.capture()?;
            video_next_at += 1.0 / a.video_fps.max(1.0);
        }

        // 追従誤差と速度の集計（開始 2 s 以降）。
        if t >= 2.0 {
            for i in 0..12 {
                let e = (obs.axes()[i].position_rad - held.q_des_isaac[misa_to_isaac(i)]).abs();
                track_err_max = track_err_max.max(e);
            }
            let odom_vel = odom.vel_world();
            let truth_vel = plant
                .sim()
                .body_world_linear_velocity("base")
                .unwrap_or([0.0; 3]);
            // **指令は体座標系なので、追従は体座標系で測る。** 世界系のまま
            // 平均すると、方策がヨーに流れている間は前進が過小に、横が過大に
            // 出る（円弧を描くだけで「横に流れている」ように見える）。
            // Python 参照の metrics["mean_velocity"] も quat_rotate_inverse を
            // 通した体座標系で、比較はこちらでないと成立しない。
            let odom_body = world_to_body(&inp.quat_wxyz, odom_vel);
            let truth_body = world_to_body(&inp.quat_wxyz, truth_vel);
            vx_sum += odom_body[0];
            vy_sum += odom_body[1];
            vx_truth_sum += truth_body[0];
            vy_truth_sum += truth_body[1];
            vx_world_sum += truth_vel[0];
            vy_world_sum += truth_vel[1];
            wz_truth_sum += inp.gyro_rad_s[2];
            // 方策に実際に入った速度。GRU の凍結推定器は契約の内側で作るので、
            // ここを出さないと「方策が何を信じて歩いているか」が見えない。
            if let Some(v) = ctl.velocity_fed() {
                vx_fed_sum += v[0];
                vy_fed_sum += v[1];
                fed_n += 1;
            }
            vx_n += 1;
            for (leg, candidate) in odom.candidates_world().iter().enumerate() {
                if let Some(v) = candidate {
                    for axis in 0..3 {
                        candidate_sum[leg][axis] += v[axis];
                    }
                    candidate_n[leg] += 1;
                }
            }
        }

        // ── viz: planned（指令）と measured（MuJoCo 実測）を対で流す ──
        if let Some(p) = publisher.as_mut() {
            let mut planned = JointVec::zeros();
            let mut measured = JointVec::zeros();
            for i in 0..12 {
                let (leg, j) = (i / 3, i % 3);
                // Torque モードでは position_rad を載せないので、方策の
                // 目標そのものを planned として流す。
                planned.legs[leg][j] = held.q_des_isaac[misa_to_isaac(i)];
                measured.legs[leg][j] = obs.axes()[i].position_rad;
            }
            let stance_now: [bool; 4] =
                core::array::from_fn(|l| obs.contacts.get(l).copied().flatten().unwrap_or(false));
            let view = viz::BodyView {
                xy: [base[0], base[1]],
                yaw: imu.rpy_rad[2],
                z: base[2],
                rp: [0.0, 0.0],
                stance: stance_now,
            };
            let measured_view = viz::BodyView {
                rp: [imu.rpy_rad[0], imu.rpy_rad[1]],
                ..view
            };
            p.maybe_publish(|seq| {
                viz::Frames::both(
                    viz::frame(seq, t, &planned, &view),
                    viz::frame(seq, t, &measured, &measured_view),
                )
            });
        }

        // 実時間に合わせる（テレオペと見た目のため。--no-keyboard でも
        // viz が無ければ待たずに回してよいが、挙動を揃えて常に待つ）。
        if a.keyboard || a.viz {
            let next = wall_start + Duration::from_secs_f64(t + CONTROL_DT);
            if let Some(d) = next.checked_duration_since(Instant::now()) {
                std::thread::sleep(d);
            }
        }

        if status.elapsed().as_secs_f64() > 0.5 {
            eprint!(
                "\rpolicy-sim: t={t:6.1}s cmd=({:+.2},{:+.2},{:+.2}) v̂x={:+.2}m/s xy=({:+.2},{:+.2})m z={:.3}m rp=({:+4.1}°,{:+4.1}°)   ",
                cmd_applied[0],
                cmd_applied[1],
                cmd_applied[2],
                odom.vel_world()[0],
                base[0],
                base[1],
                base[2],
                imu.rpy_rad[0].to_degrees(),
                imu.rpy_rad[1].to_degrees(),
            );
            if let Some(r) = susp.as_ref() {
                eprint!("\r\npolicy-sim: {}\r", r.live_line());
            }
            if a.hold {
                let g_b = misa_policy_runner::support::projected_gravity(&inp.quat_wxyz);
                let q = &inp.joint_q_go2; // Go2 SDK 順 = FR, FL, RR, RL × hip/thigh/calf
                eprintln!(
                    "\r\npolicy-sim: hold  重力方向 g=({:+.3},{:+.3},{:+.3})  \
                     ジャイロ=({:+.3},{:+.3},{:+.3}) rad/s\r\n\
                     \x20          関節角 FR({:+.2},{:+.2},{:+.2}) FL({:+.2},{:+.2},{:+.2}) \
                     RR({:+.2},{:+.2},{:+.2}) RL({:+.2},{:+.2},{:+.2}) rad\r",
                    g_b[0], g_b[1], g_b[2],
                    inp.gyro_rad_s[0], inp.gyro_rad_s[1], inp.gyro_rad_s[2],
                    q[0], q[1], q[2], q[3], q[4], q[5],
                    q[6], q[7], q[8], q[9], q[10], q[11],
                );
            }
            use std::io::Write as _;
            let _ = std::io::stderr().flush();
            status = Instant::now();
        }
        k += 1;
    }
    quit.store(true, Ordering::Relaxed);
    if let Some(h) = kb {
        let _ = h.join();
    }

    let base = plant.base_position().unwrap_or([0.0; 3]);
    eprintln!(
        "\npolicy-sim: {:.1} s / 変位 ({:+.2}, {:+.2}) m / 最終高さ {:.3} m / \
         追従誤差 max {:.3} rad / v̄x(t≥2s, 体系) 真値 {:+.3} / オドメトリ {:+.3} m/s",
        k as f64 * CONTROL_DT,
        base[0],
        base[1],
        base[2],
        track_err_max,
        if vx_n > 0 {
            vx_truth_sum / vx_n as f64
        } else {
            0.0
        },
        if vx_n > 0 { vx_sum / vx_n as f64 } else { 0.0 },
    );
    if let Some(sv) = &servo {
        eprintln!(
            "policy-sim: 方位保持 KP {:.2} KI {:.2} / 平均|補正| {:.3} rad/s / 終端方位誤差 {:+.2}°",
            sv.kp,
            sv.ki,
            sv.mean_abs_corr(),
            sv.last_err.to_degrees()
        );
    }
    if vx_n > 0 {
        eprintln!(
            "policy-sim: v̄y(t≥2s, 体系) 真値 {:+.3} / オドメトリ {:+.3} m/s / ω̄z {:+.3} rad/s",
            vy_truth_sum / vx_n as f64,
            vy_sum / vx_n as f64,
            wz_truth_sum / vx_n as f64,
        );
        // 世界系も出す。体系と大きく食い違うときは方策がヨーに流れている
        // （円弧を描いている）という意味で、横に流されているのとは別物。
        eprintln!(
            "policy-sim: 参考 v̄(t≥2s, 世界系) 真値 ({:+.3}, {:+.3}) m/s",
            vx_world_sum / vx_n as f64,
            vy_world_sum / vx_n as f64,
        );
        if fed_n > 0 {
            // 方策の入力 vs 真値。ハードウェアには真値が無いので、ここで
            // 系統誤差の大きさを掴んでおく（実機では推定器と脚オドメトリの
            // 突き合わせが同じ役をする）。
            let fed = [vx_fed_sum / fed_n as f64, vy_fed_sum / fed_n as f64];
            eprintln!(
                "policy-sim: 方策への速度入力(t≥2s, 体系) ({:+.3}, {:+.3}) m/s — \
                 真値との差 ({:+.3}, {:+.3})",
                fed[0],
                fed[1],
                fed[0] - vx_truth_sum / vx_n as f64,
                fed[1] - vy_truth_sum / vx_n as f64,
            );
        }
    }
    if let Some(st) = a.stairs.as_ref() {
        // go2_rl の採点規則（`steps_of`）と同じ: 地形高さ ÷ 蹴上げ。
        eprintln!(
            "policy-sim: 段差 胴体下の最高地形 {:.3} m = {:.2} 段 / {} 段",
            max_terrain_under,
            max_terrain_under / st.rise_m,
            st.steps,
        );
        // 参考。採点には使わない（§110 でゲートの効きを見るため）。
        eprintln!(
            "policy-sim: 段差 参考 ゲート無しの最高地形 {:.3} m = {:.2} 段",
            max_terrain_raw,
            max_terrain_raw / st.rise_m,
        );
    }
    eprintln!(
        "policy-sim: 姿勢範囲 |roll|max {:.2}° / |pitch|max {:.2}° / \
         **tilt max {:.2}°**（中止の線 {:.0}°） / z [{:.3}, {:.3}] m",
        roll_abs_max.to_degrees(),
        pitch_abs_max.to_degrees(),
        tilt_abs_max.to_degrees(),
        a.tilt_abort_deg,
        z_min,
        z_max,
    );
    if stance_ticks > 0 {
        // **`if vx_n > 0` の外に出した**（§119 E.15）—— この行は元々
        // 速度の集計（t ≥ 2 s）の中にいて、**2 s 未満の走行では消えていた**。
        // 「行が出ない」は「異常が無い」と同じ見え方になる（§119 E.6）。
        eprintln!(
            "policy-sim: 接地判定 平均 {:.2} 本/周期（4 本中）、接触センサが取れなかった足 {:.1} %",
            stance_n_sum as f64 / stance_ticks as f64,
            100.0 * contact_none_sum as f64 / (4.0 * stance_ticks as f64)
        );
    }
    if vx_n > 0 {
    if slip_n > 0 {
        eprintln!(
            "policy-sim: 接地足の滑り |v_foot| 平均 {:.3} m/s（前後成分の平均 {:+.3}、n={}）",
            slip_sum / slip_n as f64,
            slip_x_sum / slip_n as f64,
            slip_n
        );
    }
        for (leg, name) in ["FL", "FR", "RL", "RR"].iter().enumerate() {
            let n = candidate_n[leg];
            if n > 0 {
                eprintln!(
                    "policy-sim: odom candidate {name}: contact {:.1}% mean=({:+.3},{:+.3},{:+.3}) m/s",
                    100.0 * n as f64 / vx_n as f64,
                    candidate_sum[leg][0] / n as f64,
                    candidate_sum[leg][1] / n as f64,
                    candidate_sum[leg][2] / n as f64,
                );
            }
        }
    }
    // ── 見張りの集計（§119 E.15）。**必ず印字する** ——「行が出ない」は
    // 「異常が無い」と同じ見え方になるので、無いことに気づけない
    // （§119 E.6 の 6 型め: 走らせたものが作ったものではなかった）。
    eprintln!(
        "policy-sim: 接地の見張り（§119 E.4）: 4 脚とも非接地 {}/{k} 周期（{:.1} %）、\
         最長 {:.0} ms、警告 {} 回（線 {:.0} ms）。\
         内訳 接地 {} / 非接地 {} / センサ無し {}。\
         **sim のしきい値は 5 N で実機は 20 N（移植できていない）**",
        ncw.ticks,
        100.0 * ncw.ticks as f64 / (k as f64).max(1.0),
        ncw.run_max_ms(),
        ncw.episodes,
        a.no_contact_warn_ms,
        ct_counts[0],
        ct_counts[1],
        ct_counts[2],
    );
    eprintln!(
        "policy-sim: 追従の見張り（§119 E.5）: 指令が動いた窓 {}（sim 時刻で {:.1} s ごと）、\
         そのうち実測が動かなかった窓 {}、可動域比の最小 {}",
        trw.wins,
        a.track_win_s,
        trw.dead,
        trw.ratio_min_str("—（指令が動く窓が無かった。--hold なら正常）")
    );
    if let Some(r) = susp.as_ref() {
        r.print("policy-sim");
    }
    match fell {
        Some(reason) => Err(format!("policy-sim: {reason}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::rewrite_misa;

    const SAMPLE: &str = r#"[[link.joint]]
name = "FL_hip_joint"
type = "revolute"
damping = 2.0
friction = 0.0

[[link.joint]]
name = "FL_foot_fixed"
type = "fixed"
damping = 0.0

[[link.collision]]

[link.collision.physics]
friction = [
    0.8,
    0.02,
    0.01,
]
priority = 1
"#;

    /// 可動関節の粘性だけを書き換え、固定ジョイントは数えない（既存の挙動）。
    #[test]
    fn damping_touches_only_movable_joints() {
        let (out, joints, _, _) = rewrite_misa(SAMPLE, 0.1, None, None);
        assert_eq!(joints, 1);
        assert!(out.contains("damping = 0.1"));
        assert!(out.contains("damping = 0.0"), "固定ジョイントはそのまま");
    }

    /// 接触 geom の slide 成分だけを差し替える。torsional / rolling と、
    /// 関節の乾性摩擦（スカラの `friction = 0.0`）には触らない。
    #[test]
    fn friction_rewrites_the_slide_component_of_contact_geoms_only() {
        let (out, _, contacts, _) = rewrite_misa(SAMPLE, 0.1, Some(0.4), None);
        assert_eq!(contacts, 1);
        assert!(out.contains("    0.4,\n"), "slide 成分: {out}");
        assert!(out.contains("    0.02,"), "torsional はそのまま");
        assert!(out.contains("    0.01,"), "rolling はそのまま");
        assert!(out.contains("friction = 0.0"), "関節の乾性摩擦はそのまま");
        assert!(!out.contains("    0.8,"), "元の slide が残っている: {out}");
    }

    /// 摩擦を指定しなければ .misa の接触摩擦は一切変わらない。
    #[test]
    fn without_friction_the_contacts_are_untouched() {
        let (out, _, contacts, _) = rewrite_misa(SAMPLE, 0.1, None, None);
        assert_eq!(contacts, 0);
        assert!(out.contains("    0.8,"));
    }

    /// 1 行形の配列でも slide 成分だけを差し替える。
    #[test]
    fn single_line_friction_array_is_rewritten_in_place() {
        let text = "damping = 2.0\nfriction = [0.8, 0.02, 0.01]\n";
        let (out, joints, contacts, _) = rewrite_misa(text, 0.1, Some(0.4), None);
        assert_eq!((joints, contacts), (1, 1));
        assert_eq!(out, "damping = 0.1\nfriction = [0.4, 0.02, 0.01]\n");
    }
}

