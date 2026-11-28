//! `policy` サブコマンド — MIT モード RL 方策（Natural 契約）を実機で回す。
//!
//! misa-runner の `run` ループは使わない: あちらは歩容コントローラに配線が
//! 固定で、50 Hz 推論 + 500 Hz MIT 指令 + 毎周期の τ_ff という二層構造の
//! 差し込み口が無い。ここで Go2Plant を**具象型のまま**使い、自前の 500 Hz
//! ループを回す（misa-runner にコントローラの seam が入ったら移す）。
//!
//! ```text
//! go2-run policy --model exported/policy.onnx [--estimator estimator.onnx]
//!                [--estimator-bias 0.069]
//!                [--iface eth0]
//!                [--vx V] [--vy V] [--wz W] [--duration S]
//!                [--stride-gain 1.55] [--yaw-stride-gain 2.0]
//!                [--body-height 0.30 | --low-stance]
//!                [--vx-max 0.6] [--joint-damping 0.2] [--hold]
//!                [--suspend] [--no-keyboard] [--no-release]
//! ```
//!
//! `--suspend` は**吊って回すとき**（立ち上げ手順の手順 4・5）に付ける。
//! 脚の発振と左右差を数で出す（`src/suspend.rs`）。`--sim` では胴体を
//! 世界に溶接して足を浮かせるので、吊り台そのものが予行できる。
//!
//! 立位高さ: `--body-height` は旋回ストライドゲインを自動で較正し直す
//! (`TrajectoryCfg::with_height`)。低くすると同じ方策が旋回を過追従する
//! ため（0.21 m で 133%）で、明示の `--yaw-stride-gain` があればそちらが
//! 優先される。`--low-stance` は推奨の 0.22 m / 1.644 の別名。
//! 同じ ONNX のまま立位の押し耐性が 11% → 60%、耐力が体重比 0.37 →
//! 0.54–0.80 に上がり、学習範囲内 (|vx| ≤ 0.16 m/s) の追従は同等以上。
//! 代償は腹下クリアランスが 8 cm 減ること。段差を越える場面では 0.30 m
//! に戻す（go2_rl `doc/push_robustness.md` §7）。
//!
//! 段取り（go2-gait-runner の policy モードで実証済みの形）:
//!   A. sport_mode 解除 → 実測姿勢から方策の既定姿勢へ 3 s ランプ（kp 0→45）
//!   B. 0.5 s 保持 → クロックをリセットして方策ループ
//!   C. q/Esc か --duration で抜け、伏せ姿勢へ 2.5 s ランプ → 脱力
//!
//! 安全側: 観測スクリーンの異常・推論失敗は直前の指令を保持（連発で中断）、
//! 傾き 35° で即脱力（立て直しより転倒完了のほうが安全）。

use crate::stairs::StairsSpec;
use crate::watchers::{ContactWatch, TrackWatch};
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use misa_policy_runner::go2::{
    clamp_cmd, dc_motor_clip, effort_limit_isaac, GO2_TO_ISAAC, ISAAC_TO_GO2,
};
use misa_policy_runner::gru::{HistoryVelocityEstimator, VelocitySource};
use misa_policy_runner::blind::{clamp_blind_cmd, BlindController};
use misa_policy_runner::{
    clamp_gru_cmd, clamp_pure_cmd, graph_input_arity, BaseState, NaturalController, ObsInput,
    OnnxPolicy, PolicyTick, PureController, PureGruController, RecurrentOnnxPolicy, TrajectoryCfg,
};

use crate::backend::{iface_from_env, release_sport_mode};
use crate::estimator::LegOdometry;
use crate::go2_plant::{Go2Plant, CONTACT_THRESHOLD, MISA_LEG_TO_GO2_FOOT};

/// 500 Hz の低レベル周期。
const CONTROL_DT: f64 = 0.002;
/// 50 Hz 推論（10 tick に 1 回）。
const DECIMATION: u64 = 10;
const RAMP_SECS: f64 = 3.0;
const FOLD_SECS: f64 = 2.5;
/// 伏せ姿勢（Go2 モータ順 FR,FL,RR,RL × hip/thigh/calf。go2-gait-runner と同じ）。
const LIE_POS: [f64; 12] = [
    0.0, 1.36, -2.65, // FR
    0.0, 1.36, -2.65, // FL
    -0.2, 1.36, -2.65, // RR
    0.2, 1.36, -2.65, // RL
];
/// これを超えたら即脱力（度）。既定 35°。
///
/// **段差では上げること。** 盲目段差の方策は、**登りきる試行でも**胴体を
/// 大きく傾ける（MuJoCo 実測: 下り 200 mm で最大 39.8°、登り中は 50° 超）。
/// 35° のままだと**成功している登坂を中断してしまう**。
/// 段差を走らせるときは `--tilt-abort 65` 程度にする
/// （転倒の判定に使っている 45° より上、完全な横転 90° より下）。
/// 平地のテレオペでは既定のままでよい。
const TILT_ABORT_DEG_DEFAULT: f64 = 35.0;
/// 推論失敗・観測異常がこの回数続いたら中断。
const MAX_CONSECUTIVE_FAULTS: u32 = 10;
/// 観測がこの時間より古い 2 ms 周期を `faults` に数える（§103 の縁）。
const STALE_TICK_MS: f64 = 20.0;
/// 観測が古いまま続いたときに一度だけ警告する [ms]。0 で無効。
const STALE_WARN_MS_DEFAULT: f64 = 100.0;
/// 観測が古いまま続いたら脱力して中断する [ms]。0 で無効。
///
/// **なぜ `faults` と別に持つか**（go2_rl §119 E.1）。500 Hz の輪は
/// `state_age() > 20 ms` で `faults += 1` するが、50 Hz の推論が成功すると
/// `faults = 0` に戻す（**古い観測は数値としては正常**なので推論は成功し
/// 続ける）。推論は `DECIMATION = 10` tick ごとなので `faults` は 10 に
/// 届く前に必ず戻され、**古さだけでは `MAX_CONSECUTIVE_FAULTS` に到達
/// できない**。実測（`go2-fake-robot --drop-after 6`、走行 12 s）:
/// 推論 601 tick 中 475 が 20 ms 超、**最大 9508 ms = 9.5 秒前の観測**でも
/// 中断しなかった。実機では「線が抜けた後も 500 Hz で脚を駆動し続ける」。
///
/// **既定 500 ms の理由**: 予行の実測で古さは `<2 ms` が 448/451（最大
/// 3.8 ms）なので 100 ms は既に桁で外。一過性の途切れで**階段の途中に
/// 寝かせたくない**ので中止は 500 ms（= 250 周期の開ループ）に置き、
/// 行動は**既にある中止路と同じ即脱力**にする（`--tilt-abort` と同じ。
/// 観測が無い状態で 2.5 s かけて伏せへランプするのは、実姿勢が分からない
/// まま動かすことになる）。
///
/// **射程は方策の輪だけ** —— 段 A（既定姿勢へのランプ）と段 C（伏せ）は
/// 設計上もともと開ループなので見ていない。
const STALE_ABORT_MS_DEFAULT: f64 = 500.0;
/// 4 脚とも非接地がこの時間続いたら 1 回だけ警告する [ms]。0 で無効。
///
/// **なぜ要るか**（go2_rl §119 E.4）。手順書は速度推定器を「実機で最初に
/// 疑うところ」と名指ししているのに、**壊れても誰も言わなかった**。
/// 盲目段差の契約は歩容計画を持たないので接地マスクを**足裏力センサ**から
/// 作る。センサが死ぬ（常に 0）と接地脚が無くなり、脚オドメトリは
/// **恒等的に 0** を出す —— 劣化ではなく 0。観測 48 には胴体速度が
/// 入っているので、**歩いている間ずっと「止まっている」と方策に教える**。
/// 予行で実測（`go2-fake-robot --no-foot-force`）: `v=(+0.00,+0.00)` が
/// 最後まで並ぶだけで、警告も中断も出なかった。
///
/// **警告だけで中断はしない。** 4 脚非接地は転倒中にも起きるし、行動の
/// 選択（脱力か保持か）は運転者の判断。ここは**黙らせないことだけ**が仕事。
/// 300 ms にしたのは、0.3 m/s で歩く 4 足が 4 脚とも浮く時間ではないから。
pub(crate) const NO_CONTACT_WARN_MS_DEFAULT: f64 = 300.0;

/// 追従の見張りの窓 [s]。0 で無効。
///
/// **なぜ要るか**（go2_rl §119 E.5）。機体が `lowcmd` を捨てると
/// （CRC 不一致・`sport_mode` がまだモータを握っている・モータ未有効化）
/// **配線もトピックも正常なのに脚が一切動かない**。予行で実測
/// （`go2-fake-robot --freeze`、走行 8 s）: 古さの見張り 0 回・接地 0.0 %・
/// `LowState 新着` 500 Hz —— **見張りは全部緑のまま走り切った**。
/// 唯一の手がかりは `v=(+0.00,+0.00)` と `h=0.09m` で、どちらも
/// **別の故障（足裏力の死・静止）と同じ見え方**。
///
/// **誤差ではなく可動域の比で見る。** 追従誤差に閾値を置くと誤爆する
/// —— 階段では `|q_des − q|` が 4 rad 規模まで出るのが**正常**
/// （`--tau-ff` の項を参照）。指令は動いているのに実測が動かない、という
/// **形**で判定する: 窓の中の可動域が「指令 > 0.10 rad かつ
/// 実測 < 0.02 rad（12 関節すべて）」。歩いていれば 12 関節すべてが動くので
/// 誤爆しない。`--hold` は指令が動かないので窓が立たず黙る。
///
/// **警告だけで中断はしない**（接地の見張りと同じ理由。行動の選択は運転者）。
pub(crate) const TRACK_WIN_S_DEFAULT: f64 = 1.0;
/// 窓を判定に数える最小の**指令の**可動域 [rad]。
pub(crate) const TRACK_DES_MIN_RAD: f64 = 0.10;
/// 「どの関節も動いていない」と見る**実測の**可動域の上限 [rad]。
pub(crate) const TRACK_MEAS_MAX_RAD: f64 = 0.02;

/// sim 専用の**故障の注入**（§119 E.15）。実機の経路（`policy.rs` の制御）には
/// 一切入らない —— `policy_sim.rs` だけが読む。
///
/// **なぜ要るか**: 接地と追従の見張りを sim に移しても、**鳴らない見張りは
/// 入れたことにならない**（§119 E.5 の「偶然通る検査」の裏）。歩いている機体で
/// 故障を起こして鳴らせる口が無いと、誤爆 0 は「見張りが死んでいる」と
/// 区別できない。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SimFault {
    /// 足裏力センサの死 —— 接地マスクを全 false にする（§119 E.4 の実物）。
    /// 見張りと**脚オドメトリの両方**に効かせる（実物でもそうなる）。
    Contacts,
    /// 機体が `lowcmd` を捨てる —— プラントへ送る目標をその時刻の姿勢に
    /// 凍結する（§119 E.5 の実物）。見張りは方策の生きた目標を見続ける。
    LowCmd,
    /// **状態の echo が凍る** —— 方策と見張りに渡す関節の実測を、その時刻の
    /// 値に凍結する。`go2-fake-robot --freeze` と同じ見え方（§119 E.5 は
    /// あれで見張りを鳴らした。あれには物理が無いので、実測が凍っても
    /// 方策は動き続ける）。物理はそのまま回る。
    Echo,
}

#[derive(Clone)]
pub(crate) struct Args {
    pub model: String,
    pub iface: Option<String>,
    pub cmd0: [f64; 3],
    pub duration: Option<f64>,
    pub cfg: TrajectoryCfg,
    pub hold: bool,
    pub keyboard: bool,
    pub release: bool,
    /// 実機ではなく MuJoCo で回す（--features sim のビルド）。
    pub sim: bool,
    /// --sim: 読み込む .misa（既定 models/unitree_go2/go2.misa）。
    pub misa: String,
    /// --sim: articara へのライブ配信（Zenoh）。
    pub viz: bool,
    pub viz_endpoint: Option<String>,
    pub viz_rate_hz: f64,
    /// --sim: 接地摩擦の滑り成分（既定 articara の 0.7）。
    pub friction: Option<f64>,
    /// |vx| の追加上限（契約のクランプの後にかける安全弁）。テレオペで
    /// プラントが支えられない速度まで上げてしまうのを防ぐ。
    pub vx_max: Option<f64>,
    /// --sim: MuJoCo の `<option impratio>`（既定 100 = Python 参照プラントと同じ）。
    pub impratio: Option<f64>,
    /// --sim: MuJoCo の `<option cone>`（既定 elliptic、同上）。
    pub cone: Option<String>,
    /// 即脱力する傾きの閾値 [度]。既定 35。**段差では 65 程度に上げる**
    /// （登りきる試行でも 50° を超えるため。詳細は `TILT_ABORT_DEG_DEFAULT`）。
    pub tilt_abort_deg: f64,
    /// 観測が古いまま続いたときに一度だけ警告する [ms]。0 で無効。
    pub stale_warn_ms: f64,
    /// 観測が古いまま続いたら脱力して中断する [ms]。0 で無効。
    /// 詳細は [`STALE_ABORT_MS_DEFAULT`]。
    pub stale_abort_ms: f64,
    /// 4 脚とも非接地が続いたら 1 回だけ警告する [ms]。0 で無効。
    /// 詳細は [`NO_CONTACT_WARN_MS_DEFAULT`]。
    pub no_contact_warn_ms: f64,
    /// 追従の見張りの窓 [s]（0 で無効）。§119 E.5。
    pub track_win_s: f64,
    /// sim 専用の故障の注入（種, 秒）。`None` で無効。**実機の経路は読まない。**
    pub sim_fault: Option<(SimFault, f64)>,
    /// 2 本目の方策（同じ契約）。用途で切り替えるために持つ。
    ///
    /// **なぜ 2 本持つか**: 段差用（P）と平地省エネ用（E）は**原理的に
    /// 両立しない**（段を越えるには脚を上げるしかないが、省エネには下げたい）。
    /// go2_rl で 7 軸試して、目標条件を落とさずに両立できたものは無かった。
    /// 契約（観測 48 / 行動 12 / Kp 25・Kd 0.5）は同じなので、
    /// **入れ替えは ONNX の差し替えだけ**で済む。
    pub model_alt: Option<String>,
    /// --sim: この時刻 [s] に `--model-alt` へ切り替える（切り替えの計測用）。
    pub swap_at_s: Option<f64>,
    /// --sim: 全可動関節のトルク上限 [N·m] を揃える。
    ///
    /// **なぜ要るか**: go2.misa は実機の定格そのままで hip/thigh 23.7・
    /// **calf 45.43** を持つが、**学習側（IsaacLab の UNITREE_GO2_CFG）は
    /// 全関節 23.5** で、Python 参照ハーネスもそれに合わせている。
    /// 平地では追従誤差が小さく上限に当たらないので差が出ないが、
    /// **階段では追従誤差が 4 rad 規模まで出て上限の領域に入る**ので、
    /// ここが違うと同じ方策でも別の挙動になる。段差を Python と比べるときは
    /// `--effort-limit 23.5` を付けること。
    pub effort_limit: Option<f64>,
    /// --sim: 階段を置く `蹴上げ[m],段数,踏面[m],幅[m],開始x[m]`。
    ///
    /// **なぜ要るか**: これが無いと Rust ランタイムを平地でしか閉ループで
    /// 回せず、段差の方策（go2_rl の盲目 MIT）は Python ハーネスでしか
    /// 検証できない。クロスエンジン照合が平地止まりになる。
    pub stairs: Option<StairsSpec>,
    /// --sim: フレームを PNG で書き出すディレクトリ（`--features render` で
    /// ビルドした実行ファイルだけ）。
    ///
    /// **無い実行ファイルでは黙って飛ばさずに落ちる** —— §119 E.6 の
    /// 「走らせたものが、作ったものではなかった」は**出力の行が消えるだけ**で
    /// 終了コード 0 だった。feature で分かれる旗は、無い側で必ず鳴らす。
    pub video_dir: Option<String>,
    /// --video-dir のフレーム率。制御周期とは別物（時刻で刻む）。
    pub video_fps: f64,
    /// --video-dir の画の大きさ `幅x高さ`。
    pub video_size: (u32, u32),
    /// --video-dir のカメラ `方位[deg],仰角[deg],距離[m],注視点の高さ[m]`。
    /// 方位 90 で真横、180 で真後ろ。
    pub video_cam: (f64, f64, f64, f64),
    /// --video-dir のカメラを胴体に追わせず `x,y` に固定する。
    /// **地面が無地だと追従カメラでは進んで見えない。**
    pub video_fixed: Option<[f64; 2]>,
    /// --sim: 関節の受動粘性（N·m·s/rad）を .misa の値から差し替える。
    /// go2.misa は MuJoCo Menagerie 由来の 2.0 で、数値安定性向けの
    /// 保守的な値。実機はこれよりずっと小さい（詳細は README）。
    pub joint_damping: Option<f64>,
    /// Apply the measured contact-foot slip curve to Pure76 velocity input.
    pub odom_calibrated: bool,
    /// GRU 契約の凍結速度推定器（6×73 → 3）。再帰グラフには必須で、
    /// `--gru-host-velocity` を付けたときだけ省ける。
    pub estimator: Option<String>,
    /// 指令の加速度上限（m/s²、0 で無効）。既定は**学習側と同じ 0.5**。
    /// 学習の指令生成（mit_rl commands_custom RampedHighSpeedVelocityCommand）は
    /// 全ての指令変化を 0.5 m/s² / 0.7 rad/s² で制限している。ランタイムは
    /// これまで制限せず、数字キーや --vx が 1 tick で飛んでいた。
    pub cmd_accel: f64,
    /// 指令ヨー加速度の上限（rad/s²、0 で無効）。学習側は 0.7。
    pub cmd_yaw_accel: f64,
    /// GRU 契約の速度入力を推定器ではなく脚オドメトリにする（診断用）。
    /// 契約から外れる — 別の入力分布になる（doc/gru_deploy.md）。
    pub gru_host_velocity: bool,
    /// Diagnostic mirrored GRU calf-position blend. Zero keeps the trained contract.
    pub gru_symmetric_calf_weight: f64,
    /// Diagnostic low-speed vx scaling fed to the GRU and estimator; tapers to 1 at 0.6 m/s.
    pub gru_vx_gain: f64,
    /// 凍結推定器の vx の測定オフセット [m/s]。指令があるときだけ推定値から引く。
    /// 推定器は学習時と違うプラントで前進速度を過大に返し、**静止していても**
    /// +0.062〜0.076 m/s を報告する（MuJoCo 3 プラント実測）ので、乗算では消せない。
    /// 0.069 を引くと 0.3 m/s の追従が 86 → 91 %、0.2 m/s が 69 → 76 %、傾きは不変。
    /// go2_rl/doc/gru_estimator_bias_correction.md。**実機では静止させて実測すること。**
    pub estimator_vx_bias: f64,
    /// **吊った状態で回している**（立ち上げ手順の手順 4・5）。
    ///
    /// `--sim` では胴体を世界に溶接して足を浮かせる（吊り台の代わり）。
    /// 実機では物理は変わらない — 変わるのは**診断の出力**で、脚の
    /// 発振（|dq| と振動周波数）と左右差を数で出す。`src/suspend.rs`。
    ///
    /// **手順 4・5 は sim で予行できない唯一の段だった**。目で見る合否
    /// （「静かに保持」「左右が揃う」）は記録に残らず、実機と sim を
    /// 突き合わせられない。
    pub suspend: bool,
    /// 世界系ヨーの PI 方位保持 `(KP, KI)`。直進指令（|wz| < 0.05）の間、IMU の
    /// ヨーを「操作開始時のヨー + ∫指令 wz」に保つ補正を wz 指令へ足す。方策は
    /// 変えない。go2_rl/doc/gru_straightness_heading_servo_20260921.md: 親 GRU の
    /// 横流れが 1.0 m/s で −9.5 → −0.2 m、速度・姿勢の代償なし。推奨 2.0 0.5。
    pub heading_hold: Option<(f64, f64)>,
    /// 観測の胴体速度 3 要素へ足す白色雑音の σ [m/s]（0 = 入れない）。
    ///
    /// **これは劣化ではなく性能を上げるディザ**。go2_rl §104/§106 で測った:
    /// 20 cm × 10 段が 432 点満点で 392 → **423**（床 390〜395 の外）。
    /// 平地の速度追従・不整地・押し 2 面・下り・真の坂では床の中（損なし）。
    /// **代償は電力のみ**（輸送コスト CoT が 4 種のうち 3 種で +0.6〜1.1 %）。
    /// 推奨 0.05。**観測にだけ足す**（支持脚レンチの `vel_world` には触れない）
    /// — go2_rl `sim2sim_mit_go2_mujoco.py --odom-noise` と同じ注入点。
    pub odom_dither: f64,
    /// ディザの乱数の種。既定を固定にして走行を再現可能にする。
    pub odom_dither_seed: u64,
}

/// ディザ用の正規乱数。**外部クレートを足さない**（aarch64 のクロスビルドは
/// cyclonedds だけが壁なので、依存を増やさない方針。go2_rl の記憶参照）。
/// xorshift64* + Box–Muller。2 本のうち 1 本を貯めて交互に返す。
pub(crate) struct Dither {
    state: u64,
    spare: Option<f64>,
}

impl Dither {
    pub(crate) fn new(seed: u64) -> Self {
        // 種 0 は xorshift が 0 に固定されるので避ける。
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// (0, 1) の一様乱数。0 を返さない（ln(0) を避ける）。
    fn next_unit(&mut self) -> f64 {
        // 53 bit を使い、1..=2^53-1 に写す。
        let bits = self.next_u64() >> 11;
        (bits as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0)
    }

    /// 標準正規を 1 つ返す。
    pub(crate) fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.next_unit();
        let u2 = self.next_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }

    /// 胴体速度 3 要素へ σ の白色雑音を足す。σ <= 0 なら素通し。
    pub(crate) fn apply(&mut self, sigma: f64, v: [f64; 3]) -> [f64; 3] {
        if !(sigma > 0.0) {
            return v;
        }
        [
            v[0] + sigma * self.normal(),
            v[1] + sigma * self.normal(),
            v[2] + sigma * self.normal(),
        ]
    }
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        model_alt: None,
        swap_at_s: None,
        model: String::new(),
        iface: iface_from_env(),
        cmd0: [0.0; 3],
        duration: None,
        cfg: TrajectoryCfg::h30_standard(),
        hold: false,
        keyboard: true,
        release: true,
        sim: false,
        misa: "models/unitree_go2/go2.misa".into(),
        viz: false,
        viz_endpoint: None,
        viz_rate_hz: 100.0,
        friction: None,
        vx_max: None,
        impratio: None,
        cone: None,
        tilt_abort_deg: TILT_ABORT_DEG_DEFAULT,
        video_dir: None,
        video_fps: 30.0,
        video_size: (1280, 720),
        video_cam: (135.0, -20.0, 3.5, 0.35),
        video_fixed: None,
        stale_warn_ms: STALE_WARN_MS_DEFAULT,
        stale_abort_ms: STALE_ABORT_MS_DEFAULT,
        no_contact_warn_ms: NO_CONTACT_WARN_MS_DEFAULT,
        track_win_s: TRACK_WIN_S_DEFAULT,
        sim_fault: None,
        effort_limit: None,
        stairs: None,
        joint_damping: None,
        odom_calibrated: false,
        estimator: None,
        gru_host_velocity: false,
        gru_symmetric_calf_weight: 0.0,
        gru_vx_gain: 1.0,
        estimator_vx_bias: 0.0,
        cmd_accel: 0.5,
        cmd_yaw_accel: 0.7,
        heading_hold: None,
        suspend: false,
        odom_dither: 0.0,
        odom_dither_seed: 20261103,
    };
    fn val(it: &mut std::slice::Iter<'_, String>, name: &str) -> Result<f64, String> {
        it.next()
            .ok_or(format!("{name} に値がありません"))?
            .parse()
            .map_err(|e| format!("{name}: {e}"))
    }
    // --body-height recalibrates the yaw stride gain (misa_policy_runner
    // TrajectoryCfg::with_height). An explicit --yaw-stride-gain wins,
    // whatever the flag order.
    let mut yaw_gain_pinned = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => out.model = it.next().ok_or("--model に値がありません")?.clone(),
            "--iface" => out.iface = Some(it.next().ok_or("--iface に値がありません")?.clone()),
            "--vx" => out.cmd0[0] = val(&mut it, "--vx")?,
            "--vy" => out.cmd0[1] = val(&mut it, "--vy")?,
            "--wz" => out.cmd0[2] = val(&mut it, "--wz")?,
            "--duration" => out.duration = Some(val(&mut it, "--duration")?),
            "--stride-gain" => out.cfg.stride_gain = val(&mut it, "--stride-gain")?,
            "--yaw-stride-gain" => {
                out.cfg.yaw_stride_gain = Some(val(&mut it, "--yaw-stride-gain")?);
                yaw_gain_pinned = true;
            }
            "--body-height" => {
                let h = val(&mut it, "--body-height")?;
                let pinned = out.cfg.yaw_stride_gain;
                out.cfg = out.cfg.with_height(h);
                if yaw_gain_pinned {
                    out.cfg.yaw_stride_gain = pinned;
                }
            }
            "--low-stance" => {
                let pinned = out.cfg.yaw_stride_gain;
                out.cfg = TrajectoryCfg::h30_low_stance();
                if yaw_gain_pinned {
                    out.cfg.yaw_stride_gain = pinned;
                }
            }
            "--hold" => out.hold = true,
            "--suspend" => out.suspend = true,
            "--no-keyboard" => out.keyboard = false,
            "--no-release" => out.release = false,
            "--sim" => out.sim = true,
            "--misa" => out.misa = it.next().ok_or("--misa に値がありません")?.clone(),
            "--viz" => out.viz = true,
            "--viz-endpoint" => {
                out.viz_endpoint = Some(it.next().ok_or("--viz-endpoint に値がありません")?.clone())
            }
            "--viz-rate" => out.viz_rate_hz = val(&mut it, "--viz-rate")?,
            "--friction" => out.friction = Some(val(&mut it, "--friction")?),
            "--model-alt" => {
                out.model_alt = Some(it.next().ok_or("--model-alt に値がありません")?.clone())
            }
            "--swap-at" => out.swap_at_s = Some(val(&mut it, "--swap-at")?),
            "--tilt-abort" => {
                let v: f64 = val(&mut it, "--tilt-abort")?;
                if !(5.0..=89.0).contains(&v) {
                    return Err("--tilt-abort は 5〜89 度".into());
                }
                out.tilt_abort_deg = v;
            }
            "--state-stale-warn-ms" => {
                let v: f64 = val(&mut it, "--state-stale-warn-ms")?;
                if v < 0.0 {
                    return Err("--state-stale-warn-ms は 0 以上（0 で無効）".into());
                }
                out.stale_warn_ms = v;
            }
            "--state-stale-abort-ms" => {
                let v: f64 = val(&mut it, "--state-stale-abort-ms")?;
                if v < 0.0 {
                    return Err("--state-stale-abort-ms は 0 以上（0 で無効）".into());
                }
                out.stale_abort_ms = v;
            }
            "--no-contact-warn-ms" => {
                let v: f64 = val(&mut it, "--no-contact-warn-ms")?;
                if v < 0.0 {
                    return Err("--no-contact-warn-ms は 0 以上（0 で無効）".into());
                }
                out.no_contact_warn_ms = v;
            }
            "--track-win-s" => {
                let v: f64 = val(&mut it, "--track-win-s")?;
                if v < 0.0 {
                    return Err("--track-win-s は 0 以上（0 で無効）".into());
                }
                out.track_win_s = v;
            }
            "--sim-fault" => {
                let v = it.next().ok_or("--sim-fault に値がありません（例 contacts@5）")?;
                let (kind, at) = v
                    .split_once('@')
                    .ok_or("--sim-fault は `種@秒`（例 contacts@5、lowcmd@5）")?;
                let at: f64 = at
                    .parse()
                    .map_err(|_| format!("--sim-fault の秒が読めません: {at}"))?;
                if at < 0.0 {
                    return Err("--sim-fault の秒は 0 以上".into());
                }
                let kind = match kind {
                    "contacts" => SimFault::Contacts,
                    "lowcmd" => SimFault::LowCmd,
                    "echo" => SimFault::Echo,
                    other => {
                        return Err(format!(
                            "--sim-fault の種は contacts / lowcmd / echo（{other} は知らない）"
                        ))
                    }
                };
                out.sim_fault = Some((kind, at));
            }
            "--effort-limit" => out.effort_limit = Some(val(&mut it, "--effort-limit")?),
            "--stairs" => {
                let v = it.next().ok_or("--stairs に値がありません")?;
                out.stairs = Some(StairsSpec::parse(v)?);
            }
            "--video-dir" => {
                out.video_dir = Some(it.next().ok_or("--video-dir に値がありません")?.clone())
            }
            "--video-fps" => {
                let v: f64 = val(&mut it, "--video-fps")?;
                if !(1.0..=120.0).contains(&v) {
                    return Err("--video-fps は 1〜120".into());
                }
                out.video_fps = v;
            }
            "--video-size" => {
                let v = it.next().ok_or("--video-size に値がありません")?;
                let (w, h) = v
                    .split_once(['x', 'X', ','])
                    .ok_or("--video-size は 幅x高さ（例 1280x720）")?;
                let w: u32 = w.trim().parse().map_err(|e| format!("--video-size 幅: {e}"))?;
                let h: u32 = h.trim().parse().map_err(|e| format!("--video-size 高さ: {e}"))?;
                // **MuJoCo のオフスクリーンバッファの既定は 640x480。**
                // 超えると**描かれた領域だけが左上に寄り、残りは初期化
                // されていないまま PNG になる** —— 枚数も大きさも正しいので
                // **検査では捕まらない**（2026-11-28 に 1280x720 で踏んだ。
                // 門は PNG を数えていて「10 枚・rc=0」で通した）。
                // 大きくするには**モデル側**に
                // `<visual><global offwidth="…" offheight="…"/></visual>`
                // が要るが、articara のエクスポータはそれを出していない。
                // **黙って壊れた絵を出すより、ここで落とす。**
                if !(64..=640).contains(&w) || !(64..=480).contains(&h) {
                    return Err(format!(
                        "--video-size は 64x64 〜 640x480（受け取った {w}x{h}）。\n\
                         640x480 は MuJoCo のオフスクリーンバッファの既定で、\n\
                         超えると**描かれた領域だけが左上に寄り、残りは\n\
                         初期化されていないまま PNG になる**（枚数も大きさも\n\
                         正しいので検査では捕まらない）。大きくするには\n\
                         モデル側の <visual><global offwidth offheight/> が要る。\n\
                         見るときに大きくしたいなら ffmpeg の scale で伸ばす。"
                    ));
                }
                out.video_size = (w, h);
            }
            "--video-cam" => {
                let v = it.next().ok_or("--video-cam に値がありません")?;
                let f: Vec<f64> = v
                    .split(',')
                    .map(|x| x.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("--video-cam: {e}"))?;
                if f.len() < 3 || f.len() > 4 {
                    return Err("--video-cam は 方位,仰角,距離[,注視点の高さ]".into());
                }
                if f[2] <= 0.0 {
                    return Err("--video-cam の距離は正".into());
                }
                out.video_cam = (f[0], f[1], f[2], *f.get(3).unwrap_or(&0.35));
            }
            "--video-fixed" => {
                let v = it.next().ok_or("--video-fixed に値がありません")?;
                let f: Vec<f64> = v
                    .split(',')
                    .map(|x| x.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("--video-fixed: {e}"))?;
                if f.len() != 2 {
                    return Err("--video-fixed は 注視点の x,y".into());
                }
                out.video_fixed = Some([f[0], f[1]]);
            }
            "--vx-max" => out.vx_max = Some(val(&mut it, "--vx-max")?),
            "--joint-damping" => out.joint_damping = Some(val(&mut it, "--joint-damping")?),
            "--odom-calibrated" => out.odom_calibrated = true,
            "--estimator" => {
                out.estimator = Some(it.next().ok_or("--estimator に値がありません")?.clone())
            }
            "--gru-host-velocity" => out.gru_host_velocity = true,
            "--gru-symmetric-calf-weight" => {
                out.gru_symmetric_calf_weight = val(&mut it, "--gru-symmetric-calf-weight")?
            }
            "--gru-vx-gain" => out.gru_vx_gain = val(&mut it, "--gru-vx-gain")?,
            "--estimator-bias" => out.estimator_vx_bias = val(&mut it, "--estimator-bias")?,
            "--cmd-accel" => out.cmd_accel = val(&mut it, "--cmd-accel")?,
            "--cmd-yaw-accel" => out.cmd_yaw_accel = val(&mut it, "--cmd-yaw-accel")?,
            "--heading-hold" => {
                let kp = val(&mut it, "--heading-hold KP")?;
                let ki = val(&mut it, "--heading-hold KI")?;
                if !(kp >= 0.0 && ki >= 0.0) || !(kp > 0.0 || ki > 0.0) {
                    return Err("--heading-hold KP KI は非負で、少なくとも一方が正".into());
                }
                out.heading_hold = Some((kp, ki));
            }
            "--odom-dither" => {
                let s = val(&mut it, "--odom-dither SIGMA")?;
                if !(s >= 0.0) {
                    return Err("--odom-dither SIGMA は非負（0 = 入れない）".into());
                }
                out.odom_dither = s;
            }
            "--odom-dither-seed" => {
                out.odom_dither_seed = it
                    .next()
                    .ok_or("--odom-dither-seed に値がありません")?
                    .parse()
                    .map_err(|e| format!("--odom-dither-seed: {e}"))?;
            }
            "--impratio" => out.impratio = Some(val(&mut it, "--impratio")?),
            "--cone" => out.cone = Some(it.next().ok_or("--cone に値がありません")?.clone()),
            other => return Err(format!("policy: 知らないオプション {other:?}")),
        }
    }
    if out.model.is_empty() {
        return Err(
            "--model PATH は必須です（exported/policy.onnx。入力が 1 本なら幅で \
             39 = Natural / 73・76 = Pure、2 本なら GRU 契約（76 + 隠れ状態 128）。\
             GRU には --estimator も要ります）"
                .into(),
        );
    }
    Ok(out)
}

/// 契約ディスパッチ — まずグラフの**入力の本数**、次に幅で判別する。
///
/// 入力 1 本: 39 = Natural（リファレンス + 残差 + τ_ff）、73/76 = Pure
/// （ネットワークのみ、76 は体速度推定を追加入力）。
/// 入力 2 本: GRU（76 + 隠れ状態 128 の再帰方策）。
///
/// **幅だけで Pure76 と GRU を見分けてはいけない** — どちらも 76 入力で、
/// 中身（隠れ状態・速度の出どころ・指令域）がまるごと違う
/// （go2_rl doc/gru_runtime_contract_audit_20260920.md）。
pub(crate) enum Ctl {
    Natural(NaturalController),
    Pure(PureController),
    Gru(PureGruController),
    /// 盲目（内界センサのみ）の段差契約: 観測 48·H、行動 12、ゲイン固定。
    /// go2_rl `artifacts/GO2_BLIND_STAIRS20.md`。
    Blind(BlindController),
}

/// 契約と噛み合わない旗を落とす。**実機（`policy::run`）と sim（`policy_sim::run`）の
/// 両方から呼ぶ**。
///
/// # なぜ 1 箇所にまとめたか（§119 E.17、2026-11-22）
///
/// `--odom-calibrated` と `--estimator` の門は**2 つのファイルに複製**されていた。
/// そこに 3 つめ（`--estimator-bias`）を足したら**実機側だけに入り**、sim で
/// 当てても鳴らなかった —— 「検査は成立するが、置いた場所では故障が起きない」
/// （§119 E.7 と同じ型）。複製があると門は必ず片方に落ちるので、呼ぶ側を 2 つに、
/// 中身を 1 つにした。
///
/// # `--estimator-bias` が 3 つめになった理由
///
/// `set_estimator_vx_bias` は [`Ctl::Gru`] の枝でしか呼ばれない。だから
/// 盲目 48 契約（配備の P）・Pure・Natural に渡すと**警告も出さずに効かない**。
/// 隣の 2 つは落とすのにこれだけ落ちていなかった（§119 E.15 の `--sim-fault` と
/// 同じ規律 —— **黙って無視される旗は、効かせたつもりで素の走行を見せる**）。
/// 盲目契約の胴体速度は**脚オドメトリ**なので、較正の口は `--odom-calibrated` と
/// 方位サーボ（`--heading-hold`）側。
pub(crate) fn check_contract_flags(a: &Args, ctl: &Ctl) -> Result<(), String> {
    if a.odom_calibrated && !ctl.wants_velocity() {
        return Err("--odom-calibrated は脚オドメトリを入力に使う契約専用です\
             （76 入力 Pure、または --gru-host-velocity の GRU）"
            .into());
    }
    if a.estimator.is_some() && !matches!(ctl, Ctl::Gru(_)) {
        return Err("--estimator は GRU 契約（2 入力グラフ）専用です".into());
    }
    if a.estimator_vx_bias != 0.0 && !matches!(ctl, Ctl::Gru(_)) {
        return Err(format!(
            "--estimator-bias は GRU 契約（2 入力グラフ）専用です —— 契約「{}」では\
             **黙って無視される**ので落とします。盲目 48 契約の胴体速度は脚\
             オドメトリなので、較正は --odom-calibrated と --heading-hold 側",
            ctl.name()
        ));
    }
    Ok(())
}

/// 走行中に方策を入れ替える。**同じ契約（盲目）どうしのみ。**
///
/// 出ていく方の `last_action` と保持関節目標を引き継ぐ。引き継がないと
/// 新しい方策は「直前に何もしていない」という嘘の観測を見ることになり、
/// 歩行中の切り替えでは分布外の入力になる（misa-policy-runner
/// `blind.rs::adopt_state` の説明）。
///
/// 契約が違う方策どうしは**観測の次元も意味も違う**ので引き継げない。
/// 黙って繋ぐと分布外のまま走るので、エラーにする。
pub(crate) fn hand_over(from: &Ctl, to: &mut Ctl) -> Result<(), String> {
    match (from, to) {
        (Ctl::Blind(a), Ctl::Blind(b)) => {
            b.adopt_state(a.last_action(), a.q_hold_isaac());
            Ok(())
        }
        _ => Err("方策の入れ替えは盲目契約どうしのみ対応しています\
                  （契約が違うと観測の意味が違うので引き継げません）"
            .into()),
    }
}

impl Ctl {
    pub(crate) fn load(a: &Args) -> Result<Self, String> {
        if !a.sim && (a.gru_symmetric_calf_weight != 0.0 || a.gru_vx_gain != 1.0) {
            return Err("mirrored GRU blend and vx calibration are SIM diagnostics only".into());
        }
        if graph_input_arity(&a.model)? == 2 {
            let policy = RecurrentOnnxPolicy::load(&a.model, 76, 128, 36)?;
            let velocity = if a.gru_host_velocity {
                if a.estimator.is_some() {
                    return Err("--gru-host-velocity と --estimator は同時に使えません".into());
                }
                eprintln!(
                    "policy: --gru-host-velocity — 速度入力に脚オドメトリを使います。\
                     GRU 契約は凍結推定器で学習しているので、これは診断用の別入力です。"
                );
                VelocitySource::Host
            } else {
                let path = a.estimator.as_deref().ok_or(
                    "GRU 契約（2 入力グラフ）には --estimator PATH が要ります\
                     （6×73 → 3 の凍結速度推定器。脚オドメトリで代用するなら \
                     --gru-host-velocity を明示してください）",
                )?;
                VelocitySource::Estimator(HistoryVelocityEstimator::load(path)?)
            };
            let mut ctl = PureGruController::new(policy, velocity)?;
            ctl.configure_symmetric_calf(a.gru_symmetric_calf_weight, a.gru_vx_gain)?;
            ctl.set_estimator_vx_bias(a.estimator_vx_bias)?;
            if a.estimator_vx_bias != 0.0 {
                eprintln!("policy: estimator vx bias {:.3} m/s subtracted while a motion is commanded",
                          a.estimator_vx_bias);
            }
            if a.gru_symmetric_calf_weight > 0.0 || a.gru_vx_gain != 1.0 {
                eprintln!("policy: diagnostic mirrored GRU calf blend weight {:.3}, vx input gain {:.3}; separate mirrored hidden state", a.gru_symmetric_calf_weight, a.gru_vx_gain);
            }
            return Ok(Ctl::Gru(ctl));
        }
        if a.gru_symmetric_calf_weight != 0.0 || a.gru_vx_gain != 1.0 {
            return Err("GRU diagnostic blend/gain flags require a 2-input GRU graph".into());
        }
        // 盲目契約は入力が 48 の倍数（履歴 H フレーム）。39/73/76 と重ならない
        // 幅なので、先に試して幅で見分ける。
        let mut blind_errs = Vec::new();
        for h in 1usize..=10 {
            match OnnxPolicy::load(&a.model, 48 * h) {
                Ok(p) => return BlindController::new(p).map(Ctl::Blind),
                Err(e) => blind_errs.push(format!("{}: {e}", 48 * h)),
            }
        }
        let mut errs = Vec::new();
        for n in [39usize, 73, 76] {
            match OnnxPolicy::load(&a.model, n) {
                Ok(p) => {
                    return if n == 39 {
                        NaturalController::new(p, a.cfg).map(Ctl::Natural)
                    } else {
                        PureController::new(p).map(Ctl::Pure)
                    };
                }
                Err(e) => errs.push(format!("{n}: {e}")),
            }
        }
        Err(format!(
            "--model は 39/73/76 入力としても、盲目契約（48 の倍数）としても\
             読めません — {} / 盲目: {}",
            errs.join(" / "),
            blind_errs.join(" / ")
        ))
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Ctl::Natural(_) => "Natural (39 入力)",
            Ctl::Pure(c) if c.wants_velocity() => "Pure (76 入力, 体速度推定つき)",
            Ctl::Pure(_) => "Pure (73 入力)",
            Ctl::Gru(c) if c.wants_host_velocity() => "GRU (76 入力 + 隠れ状態 128, 脚オドメトリ)",
            Ctl::Gru(_) => "GRU (76 入力 + 隠れ状態 128, 凍結推定器)",
            Ctl::Blind(c) if c.history_len() > 1 => "盲目段差 (48×履歴 入力, 行動 12, ゲイン固定)",
            Ctl::Blind(_) => "盲目段差 (48 入力, 行動 12, ゲイン固定)",
        }
    }

    /// 契約ごとの学習指令域クランプ。
    pub(crate) fn clamp_fn(&self) -> fn([f64; 3]) -> [f64; 3] {
        match self {
            Ctl::Natural(_) => clamp_cmd,
            Ctl::Pure(_) => clamp_pure_cmd,
            Ctl::Gru(_) => clamp_gru_cmd,
            Ctl::Blind(_) => clamp_blind_cmd,
        }
    }

    /// 方策に**実際に入った**体座標系の速度（GRU の凍結推定器は契約の内側で
    /// 速度を作るので、呼び出し側が渡した値とは限らない）。速度入力を持たない
    /// 契約では None。
    pub(crate) fn velocity_fed(&self) -> Option<[f64; 3]> {
        match self {
            Ctl::Gru(c) => Some(c.velocity_used()),
            Ctl::Natural(_) | Ctl::Pure(_) | Ctl::Blind(_) => None,
        }
    }

    /// 契約が学習した |vx| 上限（表示と既定の安全弁の根拠に使う）。
    pub(crate) fn trained_vx_max(&self) -> f64 {
        self.clamp_fn()([1e3, 0.0, 0.0])[0]
    }

    /// 呼び出し側が体速度推定（脚オドメトリ）を渡す必要があるか。
    /// GRU で凍結推定器を使う構成では false — 速度は契約の内側で作られる。
    pub(crate) fn wants_velocity(&self) -> bool {
        match self {
            Ctl::Pure(c) => c.wants_velocity(),
            Ctl::Gru(c) => c.wants_host_velocity(),
            Ctl::Blind(c) => c.wants_velocity(),
            Ctl::Natural(_) => false,
        }
    }

    /// ネットワーク入力ではなく「しゃがみ姿勢（0.30 m）で学習した契約か」。
    /// sim の初期高さの既定に使う。
    pub(crate) fn is_crouch_contract(&self) -> bool {
        matches!(self, Ctl::Pure(_) | Ctl::Gru(_))
    }
}

/// 契約クランプ + `--vx-max` の安全弁。キーボードと初期指令の両方に通す。
pub(crate) type CmdClamp = Arc<dyn Fn([f64; 3]) -> [f64; 3] + Send + Sync>;

pub(crate) fn cmd_clamp(ctl: &Ctl, vx_max: Option<f64>) -> CmdClamp {
    let base = ctl.clamp_fn();
    match vx_max {
        Some(m) => {
            let m = m.abs();
            Arc::new(move |c| {
                let mut c = base(c);
                c[0] = c[0].clamp(-m, m);
                c
            })
        }
        None => Arc::new(move |c| base(c)),
    }
}

impl Ctl {
    pub(crate) fn default_pose_isaac(&self) -> [f64; 12] {
        match self {
            Ctl::Natural(c) => c.default_pose_isaac(),
            Ctl::Pure(c) => c.default_pose_isaac(),
            Ctl::Gru(c) => c.default_pose_isaac(),
            Ctl::Blind(c) => c.default_pose_isaac(),
        }
    }

    pub(crate) fn initial_gains(&self) -> (f64, f64) {
        match self {
            Ctl::Natural(c) => c.initial_gains(),
            Ctl::Pure(c) => c.initial_gains(),
            Ctl::Gru(c) => c.initial_gains(),
            Ctl::Blind(c) => c.initial_gains(),
        }
    }

    pub(crate) fn reset(&mut self) {
        match self {
            Ctl::Natural(c) => c.reset(),
            Ctl::Pure(c) => c.reset(),
            Ctl::Gru(c) => c.reset(),
            Ctl::Blind(c) => c.reset(),
        }
    }

    pub(crate) fn gait_time_s(&self) -> f64 {
        match self {
            Ctl::Natural(c) => c.gait_time_s(),
            Ctl::Pure(c) => c.gait_time_s(),
            Ctl::Gru(c) => c.gait_time_s(),
            Ctl::Blind(c) => c.gait_time_s(),
        }
    }

    pub(crate) fn hold(&self) -> PolicyTick {
        match self {
            Ctl::Natural(c) => c.hold(),
            Ctl::Pure(c) => c.hold(),
            Ctl::Gru(c) => c.hold(),
            Ctl::Blind(c) => c.hold(),
        }
    }

    /// Natural の計画 swing。Pure / GRU は計画を持たない（呼び出し側は接地
    /// センサなり全接地なりのフォールバックを使う）。
    pub(crate) fn swing(&self) -> Option<[bool; 4]> {
        match self {
            Ctl::Natural(c) => Some(c.swing()),
            Ctl::Pure(_) | Ctl::Gru(_) | Ctl::Blind(_) => None,
        }
    }

    /// `vel_body` は体座標系の並進速度推定（Pure76 と、脚オドメトリ構成の
    /// GRU だけが消費する）。
    pub(crate) fn tick(
        &mut self,
        inp: &ObsInput,
        cmd: [f64; 3],
        vel_body: [f64; 3],
    ) -> Result<PolicyTick, String> {
        match self {
            Ctl::Natural(c) => c.tick(inp, cmd),
            Ctl::Pure(c) => c.tick(inp, cmd, vel_body),
            Ctl::Gru(c) => c.tick(inp, cmd, vel_body),
            Ctl::Blind(c) => c.tick(inp, cmd, vel_body),
        }
    }

    /// 支持脚レンチ τ_ff。Pure / GRU 契約はフィードフォワード無し（ゼロ）。
    pub(crate) fn support_torque(
        &self,
        base: &BaseState,
        cmd: [f64; 3],
        q_isaac: &[f64; 12],
    ) -> [f64; 12] {
        match self {
            Ctl::Natural(c) => c.support_torque(base, cmd, q_isaac),
            Ctl::Pure(_) | Ctl::Gru(_) | Ctl::Blind(_) => [0.0; 12],
        }
    }
}

/// 体→世界クォータニオン (w,x,y,z) のヨー角。
pub(crate) fn yaw_from_quat_wxyz(q: &[f64; 4]) -> f64 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z))
}

fn wrap_pi(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

/// 世界系ヨーの PI 方位保持 — 方策の**外側**に置く積分器。
///
/// 方策はリセット時にヨーを乱数化されて世界系の方位参照を持たず、GRU に
/// 「開始ヨーの記憶 + 積分」を求める報酬では 2 日 8 本の一因子で最大 −34 %
/// （代償付き）だった。積分器を外に置けば厳密で、実機の IMU ヨーがそのまま
/// 参照になる。親 model_49、go2.xml 参照プラント、KP 2 / KI 0.5、15 s:
/// 横流れ 0.3: −1.24 → +0.11 m、1.0: −9.47 → −0.21、1.5: −14.38 → −0.50、
/// 速度・tilt 不変、補正 0.08〜0.17 rad/s（学習分布 ±0.8 の 1/5 以下）。
/// 粘性 2.0 / μ 0.4 でも同様、KP 4 / KI 2 まで安定。
///
/// 規則（Python 参照 `sim2sim_mit_go2_mujoco.py --heading-hold` と同式）:
/// - 参照は操作開始時のヨー。直進中も旋回中も `ref += wz_user·dt` と進める
///   ので、意図した旋回は妨げない（追従 50 → 100 %）。
/// - 補正は |wz_user| < 0.05 のときだけ。積分は旋回中と clip に当たった直後は
///   凍結（anti-windup）。
/// - |e| > 45° または 停止→移動の操作開始で参照を現在ヨーに張り直す
///   （±π の折り返しで勾配が逆を向く事故を防ぐ）。
pub(crate) struct HeadingServo {
    pub kp: f64,
    pub ki: f64,
    pub clip: f64,
    reference: Option<f64>,
    integral: f64,
    last_corr: f64,
    was_moving: bool,
    pub last_err: f64,
    abs_corr_sum: f64,
    samples: u64,
}

impl HeadingServo {
    pub const STRAIGHT_WZ: f64 = 0.05;
    pub const RESET_ERR_RAD: f64 = std::f64::consts::FRAC_PI_4;

    pub fn new(kp: f64, ki: f64) -> Self {
        Self {
            kp,
            ki,
            clip: 0.30,
            reference: None,
            integral: 0.0,
            last_corr: 0.0,
            was_moving: false,
            last_err: 0.0,
            abs_corr_sum: 0.0,
            samples: 0,
        }
    }

    /// 1 tick 進めて、サーボ込みの目標指令を返す（レート制限の**手前**に置く）。
    pub fn apply(&mut self, yaw: f64, user: [f64; 3], dt: f64) -> [f64; 3] {
        let moving = user[0].abs() >= 0.05 || user[1].abs() >= 0.05;
        if self.reference.is_none() || (moving && !self.was_moving) {
            self.reference = Some(yaw);
            self.integral = 0.0;
            self.last_corr = 0.0;
        }
        self.was_moving = moving;
        let mut reference = self.reference.unwrap() + user[2] * dt;
        let mut err = wrap_pi(yaw - reference);
        if err.abs() > Self::RESET_ERR_RAD {
            reference = yaw;
            err = 0.0;
            self.integral = 0.0;
        }
        self.reference = Some(wrap_pi(reference));
        // 静止中は補正しない: IMU の yaw はジャイロ積分なので静止中も漂い、
        // それを「打ち消す」と機体がその場でじわじわ回る。移動中の数秒窓での
        // ドリフトだけを相手にする（要件: ドリフト ≪ 方策のバイアス 0.12 rad/s。
        // 15 s で |横| ≤ 0.3 m のゲートなら 1.0 m/s で 9°/min 以下）。
        let straight = moving && user[2].abs() < Self::STRAIGHT_WZ;
        let unclipped = self.last_corr.abs() < self.clip - 1.0e-9;
        if straight && unclipped {
            self.integral += err * dt;
        }
        let corr = if straight {
            (-self.kp * err - self.ki * self.integral).clamp(-self.clip, self.clip)
        } else {
            0.0
        };
        self.last_corr = corr;
        self.last_err = err;
        self.abs_corr_sum += corr.abs();
        self.samples += 1;
        [user[0], user[1], user[2] + corr]
    }

    pub fn mean_abs_corr(&self) -> f64 {
        if self.samples == 0 {
            0.0
        } else {
            self.abs_corr_sum / self.samples as f64
        }
    }
}

/// 指令のレート制限 — **学習側の指令生成と同じ処方**。
///
/// mit_rl の `RampedHighSpeedVelocityCommand` は全ての指令変化を平面
/// 0.5 m/s² / ヨー 0.7 rad/s² で制限していて、方策はステップ指令を学習中に
/// 一度も見ていない。ランタイム側は制限していなかったので、数字キー
/// （VX_PRESETS）や `--vx 1.0` が 1 tick で飛んでいた。
///
/// これが実害になることは go2.misa（粘性 0.1、足摩擦 0.8、elliptic/impratio
/// 100）で測れる: GRU 親 model_49 は 0→0.8 m/s のステップなら 15 s 走る
/// （追従 102 %）が、**0→0.9 は 1.31 s、0→1.0 は 0.83 s で転倒**（roll 57°）。
/// 同じ 1.0 m/s でもランプで入れれば走り続ける。なお Isaac では同じステップで
/// 64/64 生存（最大傾き 5.5°）なので、これは学習器では見えない転移側の穴。
pub(crate) fn rate_limit_cmd(
    current: [f64; 3],
    target: [f64; 3],
    accel: f64,
    yaw_accel: f64,
    dt: f64,
) -> [f64; 3] {
    let mut out = current;
    if accel > 0.0 {
        let d = [target[0] - current[0], target[1] - current[1]];
        let norm = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if norm > 1.0e-12 {
            let scale = (accel * dt / norm).min(1.0);
            out[0] += d[0] * scale;
            out[1] += d[1] * scale;
        }
    } else {
        out[0] = target[0];
        out[1] = target[1];
    }
    if yaw_accel > 0.0 {
        let step = yaw_accel * dt;
        out[2] += (target[2] - current[2]).clamp(-step, step);
    } else {
        out[2] = target[2];
    }
    out
}

/// ワールド系ベクトルを体座標系へ（v_b = R(q)ᵀ v_w、q は w,x,y,z）。
pub(crate) fn world_to_body(q: &[f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let qv = [x, y, z];
    let dot = qv[0] * v[0] + qv[1] * v[1] + qv[2] * v[2];
    let cross = [
        qv[1] * v[2] - qv[2] * v[1],
        qv[2] * v[0] - qv[0] * v[2],
        qv[0] * v[1] - qv[1] * v[0],
    ];
    core::array::from_fn(|i| v[i] * (2.0 * w * w - 1.0) - 2.0 * w * cross[i] + 2.0 * qv[i] * dot)
}

/// テレオペの刻み。0.02 は 1 m/s 級の方策には細かすぎる（50 回押す羽目に
/// なる）ので、通常の刻みを上げたうえで Shift の粗刻みと数字キーの直接指定を
/// 用意する。上限そのものは契約のクランプ（と --vx-max）が決める。
const STEP_VX: f64 = 0.05;
const STEP_VX_COARSE: f64 = 0.20;
const STEP_VY: f64 = 0.05;
const STEP_WZ: f64 = 0.10;
/// 数字キー 1..5 に割り当てる vx。
const VX_PRESETS: [f64; 5] = [0.2, 0.4, 0.6, 0.8, 1.0];

/// WASD テレオペ。指令は共有 cmd を書き換え、q/Esc/Ctrl-C で quit。
///
/// `swap` は **運転者による方策の切り替え要求**（`m` キー）。立てるだけで、
/// 実際の入れ替えは制御ループが `hand_over` を通して行う（キーボードの
/// スレッドから方策を触らないのは、推論と同じ tick の中で引き継がないと
/// `last_action` と関節目標が飛ぶため）。
pub(crate) fn spawn_keyboard(
    cmd: Arc<Mutex<[f64; 3]>>,
    quit: Arc<AtomicBool>,
    clamp: CmdClamp,
    swap: Arc<AtomicBool>,
) -> Result<std::thread::JoinHandle<()>, String> {
    use crossterm::event::{self, Event, KeyCode, KeyModifiers};
    use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
    enable_raw_mode().map_err(|e| format!("raw mode: {e}"))?;
    // 実効上限を出す。0.02 刻みだけだと 1.0 m/s まで 50 回押すことになり、
    // 「0.6 までしか出せない」と誤解される（実際には上限ではなく刻みの問題）。
    let vx_hi = clamp([100.0, 0.0, 0.0])[0];
    let vy_hi = clamp([0.0, 100.0, 0.0])[1];
    let wz_hi = clamp([0.0, 0.0, 100.0])[2];
    eprintln!(
        "policy: keys — W/S = vx±{STEP_VX:.2}（Shift で ±{STEP_VX_COARSE:.1}）, \
         A/D = wz±{STEP_WZ:.2}, R/F = vy±{STEP_VY:.2}\r\n\
         \x20      1..5 = vx を {P1:.1}/{P2:.1}/{P3:.1}/{P4:.1}/{P5:.1} に即設定, \
         0 か Space = 全部 0\r\n\
         \x20      **Esc / q / Ctrl-C = 終了**（伏せて抜ける。**もう一度 \
         Ctrl-C で伏せを飛ばして即脱力**）\r\n\
         \x20      m = 方策を 2 本目と入れ替え（--model-alt を指定したとき）\r\n\
         \x20      指令域: vx ≤ {vx_hi:.2}, |vy| ≤ {vy_hi:.2}, |wz| ≤ {wz_hi:.2}\r",
        P1 = VX_PRESETS[0],
        P2 = VX_PRESETS[1],
        P3 = VX_PRESETS[2],
        P4 = VX_PRESETS[3],
        P5 = VX_PRESETS[4],
    );
    Ok(std::thread::spawn(move || {
        loop {
            if quit.load(Ordering::Relaxed) {
                break;
            }
            if let Ok(true) = event::poll(Duration::from_millis(100)) {
                if let Ok(Event::Key(k)) = event::read() {
                    let mut c = cmd.lock().unwrap();
                    match k.code {
                        // Shift 併用で粗い刻み（1.0 m/s まで 5 回で届く）
                        KeyCode::Char('W') => c[0] += STEP_VX_COARSE,
                        KeyCode::Char('S') => c[0] -= STEP_VX_COARSE,
                        KeyCode::Up if k.modifiers.contains(KeyModifiers::SHIFT) => {
                            c[0] += STEP_VX_COARSE
                        }
                        KeyCode::Down if k.modifiers.contains(KeyModifiers::SHIFT) => {
                            c[0] -= STEP_VX_COARSE
                        }
                        // 数字キーで vx を直接指定（0 は停止）
                        KeyCode::Char(d @ '1'..='5') => {
                            c[0] = VX_PRESETS[(d as u8 - b'1') as usize]
                        }
                        KeyCode::Char('0') => *c = [0.0; 3],
                        KeyCode::Char('w') | KeyCode::Up => c[0] += STEP_VX,
                        KeyCode::Char('s') | KeyCode::Down => c[0] -= STEP_VX,
                        KeyCode::Char('a') | KeyCode::Left => c[2] += STEP_WZ,
                        KeyCode::Char('d') | KeyCode::Right => c[2] -= STEP_WZ,
                        KeyCode::Char('r') => c[1] += STEP_VY,
                        KeyCode::Char('f') => c[1] -= STEP_VY,
                        KeyCode::Char(' ') => *c = [0.0; 3],
                        // 方策の入れ替え要求。指令は変えない（歩いたまま替える）。
                        KeyCode::Char('m') | KeyCode::Char('M') => {
                            swap.store(true, Ordering::Relaxed)
                        }
                        KeyCode::Char('q') | KeyCode::Esc => quit.store(true, Ordering::Relaxed),
                        KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                            quit.store(true, Ordering::Relaxed)
                        }
                        _ => {}
                    }
                    *c = clamp(*c);
                }
            }
        }
        let _ = disable_raw_mode();
    }))
}

/// 緊急停止の信号（SIGINT / SIGTERM / SIGHUP）を `quit` に繋ぐ。
///
/// **塞いだ穴**（2026-11-15 の手順書監査 A1）。キーボード有効のときは
/// crossterm の raw モードが ISIG を落とすので Ctrl-C は**キーとして**届き
/// `q` と同じ路（伏せへランプ → 脱力）を通る。しかし
/// **`--no-keyboard` と、端末や ssh が落ちた場合（SIGHUP）は捕まえて
/// いなかった** —— 既定の挙動は即死で、**機体は最後の `LowCmd` を保持する
/// ので kp 25 のまま脚が突っ張って残る**。`go2-fake-robot` で実測した
/// （SIGINT rc=-2 / SIGTERM rc=-15 / SIGHUP rc=-1 で、どれも機体側は
/// `lowcmd 0 Hz … kp 25.0 kd 0.50` を最後まで報告し続けた）。
/// 異常連続と傾きの 2 路は 2026-11-15 に脱力を送るよう揃えたのに、
/// **運転者が最も反射的に押す路だけが残っていた**。
///
/// - **1 回目**: `q` と同じ（伏せへ {FOLD_SECS} s ランプ → 脱力）。
/// - **2 回目**: **伏せを飛ばして即脱力**。階段の上で畳むのが危ういときに
///   運転者が選べる口。キーボード有効のときも効く —— `quit` が立つと
///   キーボードのスレッドが raw モードを畳むので、**2 回目の Ctrl-C は
///   信号としてここへ来る**。
/// - **捕まえられない死**（SIGKILL・電源断・クラッシュ）では**脚は固まった
///   まま残る**。これはこちら側では直せない（手順書に書いた）。
fn install_signal_stop(quit: Arc<AtomicBool>, hard: Arc<AtomicBool>) {
    use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGTERM};
    for sig in [SIGINT, SIGTERM, SIGHUP] {
        let (q, h) = (quit.clone(), hard.clone());
        // ハンドラの中で触るのは atomic 2 つだけ（割り込みから呼べる操作に
        // 限る。印字も確保もしない）。
        let r = unsafe {
            signal_hook::low_level::register(sig, move || {
                if q.swap(true, Ordering::SeqCst) {
                    h.store(true, Ordering::SeqCst);
                }
            })
        };
        if let Err(e) = r {
            eprintln!("policy: 信号 {sig} を捕まえられませんでした: {e}");
        }
    }
}

fn obs_input_from(s: &unitree_go2::LowState) -> ObsInput {
    let mut inp = ObsInput::default();
    let im = &s.imu_state;
    inp.quat_wxyz = [
        im.quaternion[0] as f64,
        im.quaternion[1] as f64,
        im.quaternion[2] as f64,
        im.quaternion[3] as f64,
    ];
    inp.gyro_rad_s = [
        im.gyroscope[0] as f64,
        im.gyroscope[1] as f64,
        im.gyroscope[2] as f64,
    ];
    inp.accel_m_s2 = [
        im.accelerometer[0] as f64,
        im.accelerometer[1] as f64,
        im.accelerometer[2] as f64,
    ];
    for g in 0..12 {
        inp.joint_q_go2[g] = s.motor_state[g].q as f64;
        inp.joint_dq_go2[g] = s.motor_state[g].dq as f64;
    }
    inp
}

pub fn run(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    // **故障の注入は sim 専用**（§119 E.15）。実機で黙って無視されると
    // 「注入したつもりで健全な走行を見ている」になるので、ここで落とす。
    if a.sim_fault.is_some() && !a.sim {
        return Err("--sim-fault は --sim 専用です（実機の経路には入りません）".into());
    }
    if a.sim {
        #[cfg(feature = "sim")]
        return crate::policy_sim::run(&a);
        #[cfg(not(feature = "sim"))]
        return Err(
            "このビルドには sim が入っていません（--features sim で有効化。\
                    MUJOCO_DYNAMIC_LINK_DIR も要る）"
                .into(),
        );
    }

    let mut ctl = Ctl::load(&a)?;
    // 2 本目の方策（運転者が `m` で入れ替える）。契約が同じなので ONNX の
    // 差し替えだけで済む。段差用 ⇄ 全般用の持ち替えがこれ。
    let mut ctl_alt = match a.model_alt.as_deref() {
        Some(path) => {
            let mut alt = a.clone();
            alt.model = path.to_string();
            alt.model_alt = None;
            let c = Ctl::load(&alt)?;
            eprintln!("policy: 2 本目 {path}（{}）— `m` で入れ替え", c.name());
            Some(c)
        }
        None => None,
    };
    check_contract_flags(&a, &ctl)?;
    eprintln!(
        "policy: {} を読み込みました — 契約: {}（Natural 時 stride {:.2}/{:.2}, height {:.2} m）",
        a.model,
        ctl.name(),
        a.cfg.stride_gain,
        a.cfg.yaw_stride_gain.unwrap_or(a.cfg.stride_gain),
        a.cfg.body_height.unwrap_or(f64::NAN),
    );

    if a.release {
        release_sport_mode(a.iface.as_deref())?;
    }
    // Position モードのゲインは policy モードでは使わない（send_raw 直行）。
    let mut plant = Go2Plant::connect(a.iface.as_deref(), [45.0; 3], [2.0; 3])?;

    // **緊急停止はここで繋ぐ** —— 下の 3 s ランプの最中に Ctrl-C が来ても
    // 止まるように、方策ループより前に立てる（§119 E.6）。
    let quit = Arc::new(AtomicBool::new(false));
    let hard_stop = Arc::new(AtomicBool::new(false));
    install_signal_stop(quit.clone(), hard_stop.clone());

    // ── A: 実測姿勢 → 方策の既定姿勢（ik(trajectory(0,0))）へランプ ──
    let start: [f64; 12] = {
        let s = plant.last_state().ok_or("LowState がありません")?;
        core::array::from_fn(|j| s.motor_state[j].q as f64)
    };
    let mut default_go2 = [0.0f64; 12];
    for i in 0..12 {
        default_go2[ISAAC_TO_GO2[i]] = ctl.default_pose_isaac()[i];
    }
    let (kp0, kd0) = ctl.initial_gains();

    let loop_start = Instant::now();
    let mut tick: u64 = 0;
    let zeros = [0.0f64; 12];
    /// 1 フレーム送って絶対締切まで眠る（一様 kp/kd 用: ランプと伏せ）。
    fn emit(
        plant: &mut Go2Plant,
        tick: &mut u64,
        loop_start: Instant,
        q: &[f64; 12],
        kp: f64,
        kd: f64,
    ) -> Result<(), String> {
        let zeros = [0.0f64; 12];
        plant.send_raw(q, &zeros, &[kp; 12], &[kd; 12], &zeros)?;
        *tick += 1;
        let next = loop_start + Duration::from_secs_f64(CONTROL_DT * *tick as f64);
        if let Some(d) = next.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
        Ok(())
    }

    eprintln!("policy: 既定姿勢へ {RAMP_SECS} s でランプします（kp 0→{kp0}）");
    let ramp_n = (RAMP_SECS / CONTROL_DT) as u64;
    for i in 0..ramp_n {
        // **ランプ中の停止要求は即脱力**（まだ歩き出していないので、伏せへ
        // 畳み直すより脱力の方が安全。kp が途中の値なので、ここから
        // kp 40 の伏せランプに移ると急に固くなる）。
        if quit.load(Ordering::Relaxed) {
            eprintln!("\npolicy: ランプ中に停止要求 — **即脱力します**");
            plant.send_limp()?;
            return Ok(());
        }
        let p = i as f64 / ramp_n as f64;
        let q: [f64; 12] = core::array::from_fn(|j| (1.0 - p) * start[j] + p * default_go2[j]);
        emit(&mut plant, &mut tick, loop_start, &q, kp0 * p, kd0)?;
        plant.poll_state()?;
    }
    for _ in 0..(0.5 / CONTROL_DT) as u64 {
        if quit.load(Ordering::Relaxed) {
            eprintln!("\npolicy: ランプ中に停止要求 — **即脱力します**");
            plant.send_limp()?;
            return Ok(());
        }
        emit(&mut plant, &mut tick, loop_start, &default_go2, kp0, kd0)?;
        plant.poll_state()?;
    }

    // ── B: 方策ループ ──
    let clamp = cmd_clamp(&ctl, a.vx_max);
    if let Some(m) = a.vx_max {
        eprintln!("policy: --vx-max {m:.2} — |vx| をこの値で抑えます\r");
    }
    let cmd = Arc::new(Mutex::new(clamp(a.cmd0)));
    // `quit` / `hard_stop` は接続直後（信号を繋いだ所）で作ってある。
    let swap_req = Arc::new(AtomicBool::new(false));
    let kb = if a.keyboard {
        Some(spawn_keyboard(
            cmd.clone(),
            quit.clone(),
            clamp.clone(),
            swap_req.clone(),
        )?)
    } else {
        eprintln!(
            "policy: キーボード無効。vx={:.2} vy={:.2} wz={:.2} を保持",
            a.cmd0[0], a.cmd0[1], a.cmd0[2]
        );
        None
    };

    ctl.reset();
    let mut odom = LegOdometry::new_with_planar_slip_calibration(a.odom_calibrated);
    // 吊り診断（手順 4・5）。実機は物理が吊られているので、ここは出力だけ。
    // 脚の診断は吊りの判定に要るが、**接地したままでも取れると比較になる**
    // （起動の蹴りが吊り特有なのか方策そのものなのかは、同じ数字を接地で
    // 取らないと分からない）。GO2_TRACE_LEGS=1 でいつでも出す。
    let trace_legs = std::env::var("GO2_TRACE_LEGS").ok().as_deref() == Some("1");
    let mut susp = (a.suspend || trace_legs).then(|| {
        if a.suspend {
        eprintln!(
            "policy: --suspend — 吊った状態として診断します（脚の関節速度・\
             振動周波数・左右差）。\r\n\
             **足が床に触れていないことを目で確かめてから回すこと。**\r"
        );
        } else {
            eprintln!("policy: GO2_TRACE_LEGS=1 — 脚の診断を出します\r");
        }
        crate::suspend::SuspendReport::new(default_go2)
    });
    let mut held: PolicyTick = ctl.hold();
    let tilt_abort_rad = a.tilt_abort_deg * std::f64::consts::PI / 180.0;
    let mut faults: u32 = 0;
    let mut status = Instant::now();
    let run_start = Instant::now();
    // 観測の「古さ」の計測（go2_rl §103）。方策への要求は
    // **推論 tick で 20 ms 未満**（1 tick）で、40 ms になると 20 cm 段差の
    // 踏破が 332 → 281 点（−31）落ちる。**プロセス内の遅れは 0**（同じ 2 ms
    // 周期で読み・推定・推論・送信をしている）ので、残る未知は
    // **LowState が届く間隔と、届いた値そのものの古さ**。ここは実機でしか
    // 測れないので、推論 tick ごとに記録して終了時に出す。
    let mut age_hist = [0u64; 5]; // <2, <4, <10, <20, >=20 ms
    let mut age_max_ms = 0.0f64;
    let mut poll_new = 0u64; // 新着があった 2 ms 周期の数
    let mut poll_total = 0u64;
    let mut rtick_prev: Option<u32> = None;
    let mut rtick_gap_max = 0u32; // 機体側 tick の最大の飛び
    let mut rtick_gaps = 0u64; // 1 周期ぶんを超えた飛びの回数
    let mut abort: Option<String> = None;
    // 古さの見張りの状態（§119 E.1）。`stale_warned` は 500 Hz で同じ警告を
    // 吐かないための掛け金で、新着が戻ると外れる。
    let mut stale_warned = false;
    let mut stale_episodes: u64 = 0;
    // 接地の見張り（§119 E.4）。**警告と記録だけ**で中断はしない。
    // 状態機械は `watchers.rs` に 1 本だけある（§119 E.19）—— ここで見るのは
    // **生の足裏力**で、しきい値 20 N は実機固有（sim は 5 N）。
    let mut ncw = ContactWatch::new(a.no_contact_warn_ms, CONTROL_DT);
    // 追従の見張り（§119 E.5）。窓ごとに**可動域**を取り、指令が動いている
    // のに実測が動かない窓を数える。`q_des` は Go2 順の `q_go2`、実測は
    // `inp.joint_q_go2`。**窓の時計は実時間**（sim は sim 時刻で切る）。
    let mut trw = TrackWatch::new(TRACK_DES_MIN_RAD, TRACK_MEAS_MAX_RAD);
    let mut tr_deadline = Instant::now() + Duration::from_secs_f64(a.track_win_s.max(1e-3));
    if a.hold {
        eprintln!("policy: --hold — 方策は走らせず既定姿勢を保持して観測だけ表示します\r");
    } else {
        eprintln!("policy: RUNNING\r");
    }

    // 指令は 0 から学習時と同じレートで立ち上げる（--cmd-accel 0 で無効）。
    let mut cmd_applied = [0.0f64; 3];
let mut dither = Dither::new(a.odom_dither_seed);
        let mut servo = a.heading_hold.map(|(kp, ki)| HeadingServo::new(kp, ki));
    if let Some(sv) = &servo {
        eprintln!(
            "policy: 方位保持 ON（KP {:.2} KI {:.2}、補正 ±{:.2} rad/s、直進指令のみ）\r",
            sv.kp, sv.ki, sv.clip
        );
    }
    if a.cmd_accel > 0.0 || a.cmd_yaw_accel > 0.0 {
        eprintln!(
            "policy: 指令を {:.2} m/s² / {:.2} rad/s² で制限します（学習側と同じ。\
             解除は --cmd-accel 0 --cmd-yaw-accel 0）\r",
            a.cmd_accel, a.cmd_yaw_accel
        );
    }
    let mut k: u64 = 0;
    'run: while !quit.load(Ordering::Relaxed) {
        if let Some(d) = a.duration {
            if run_start.elapsed().as_secs_f64() >= d {
                break;
            }
        }
        let got_new = plant.poll_state()?;
        poll_total += 1;
        if got_new {
            poll_new += 1;
        }
        let cmd_target = *cmd.lock().unwrap();
        let (inp, q_isaac_meas, dq_go2) = {
            let s = plant.last_state().ok_or("LowState がありません")?;
            let inp = obs_input_from(s);
            let mut qi = [0.0f64; 12];
            for g in 0..12 {
                qi[GO2_TO_ISAAC[g]] = inp.joint_q_go2[g];
            }
            (inp, qi, inp.joint_dq_go2)
        };

        // 観測が腐ったら（バス断など）保持のまま数えて中断へ。
        // **この 20 ms は §103 の崖のちょうど縁**（20 ms は許容の端、40 ms で
        // 明確に落ちる）。分布は下で記録する。
        //
        // **`faults` はこれだけでは中断に届かない。** 50 Hz の推論が成功すると
        // `faults = 0` に戻るので、古さは 10 に達する前に必ず消される
        // （go2_rl §119 E.1。実測で 9.5 秒前の観測のまま走り続けた）。だから
        // **古さの中断は下の `age_ms` で別に見る**。この行は異常と併せて
        // 数える意味で残している。
        let age_ms = plant.state_age().as_secs_f64() * 1e3;
        if age_ms > STALE_TICK_MS {
            faults += 1;
        }

        // **古さ専用の見張り**（§119 E.1）。`state_age()` は新着まで単調に
        // 増えるので、古さそのものが「古いまま続いた時間」になる。
        if a.stale_abort_ms > 0.0 && age_ms >= a.stale_abort_ms {
            plant.send_limp()?;
            abort = Some(format!(
                "LowState が {age_ms:.0} ms 届いていません — 脱力して中断しました（中止の線 {:.0} ms。iface / 配線 / 機体の電源を確認）",
                a.stale_abort_ms
            ));
            break 'run;
        }
        if a.stale_warn_ms > 0.0 && age_ms >= a.stale_warn_ms {
            if !stale_warned {
                stale_warned = true;
                stale_episodes += 1;
                eprintln!(
                    "policy: **LowState が {age_ms:.0} ms 届いていません**（中止は {:.0} ms）\r",
                    a.stale_abort_ms
                );
            }
        } else {
            stale_warned = false;
        }
        if k % DECIMATION == 0 {
            let ms = plant.state_age().as_secs_f64() * 1e3;
            if ms > age_max_ms {
                age_max_ms = ms;
            }
            let b = if ms < 2.0 {
                0
            } else if ms < 4.0 {
                1
            } else if ms < 10.0 {
                2
            } else if ms < 20.0 {
                3
            } else {
                4
            };
            age_hist[b] += 1;
        }
        if got_new {
            // 機体側の tick（LowState の uint32。単位は機体の周期）。
            // **飛べばその分だけ観測が古い。** 届かない区間は値が据え置きに
            // なるので、tick の飛びは「推定が更新されない時間」そのもの。
            if let Some(s) = plant.last_state() {
                let t = s.tick;
                if let Some(prev) = rtick_prev {
                    let d = t.wrapping_sub(prev);
                    if d > 1 {
                        rtick_gaps += 1;
                    }
                    if d > rtick_gap_max {
                        rtick_gap_max = d;
                    }
                }
                rtick_prev = Some(t);
            }
        }

        // 傾きの即時脱力（projected gravity の z から）。
        let g_b = misa_policy_runner::support::projected_gravity(&inp.quat_wxyz);
        let tilt = (-g_b[2]).clamp(-1.0, 1.0).acos();
        if tilt > tilt_abort_rad {
            plant.send_limp()?;
            abort = Some(format!(
                "傾き {:.0}° — 脱力して中断しました",
                tilt.to_degrees()
            ));
            break 'run;
        }

        // 脚オドメトリの接地マスク。Natural は計画 swing の否定でよいが、
        // Pure 契約は歩容計画を持たないので足裏力センサで測る（脚順 FL,FR,
        // RL,RR ← foot_force の FR,FL,RR,RL）。センサが無い個体では全接地に
        // 落ちる（推定速度が鈍るだけで、方策は落ちない — sim で確認済み）。
        let stance = match ctl.swing() {
            Some(sw) => [!sw[0], !sw[1], !sw[2], !sw[3]],
            None => {
                let s = plant.last_state().ok_or("LowState がありません")?;
                core::array::from_fn(|leg| {
                    s.foot_force[MISA_LEG_TO_GO2_FOOT[leg]] as f64 > CONTACT_THRESHOLD
                })
            }
        };
        // **接地の見張り**（§119 E.4）。`stance` ではなく**生の足裏力**を見る
        // —— 歩容計画を持つ契約は `ctl.swing()` から接地マスクを作るので、
        // センサが死んでいても `stance` には出ない。壊れているのはセンサ。
        if let Some(st) = plant.last_state() {
            let none_down = (0..4)
                .all(|leg| (st.foot_force[MISA_LEG_TO_GO2_FOOT[leg]] as f64) <= CONTACT_THRESHOLD);
            if let Some(ms) = ncw.tick(none_down) {
                eprintln!(
                    "policy: **4 脚とも非接地が {ms:.0} ms 続いています**（足裏力 {:?}、しきい値 {CONTACT_THRESHOLD:.0}）\r",
                    st.foot_force
                );
                eprintln!(
                    "policy:   **脚オドメトリは恒等的に 0 を出し、観測の胴体速度が\
                     ずっと 0 になる**（§119 E.4）。中断はしない\r"
                );
            }
        }
        odom.update(
            &inp.quat_wxyz,
            inp.gyro_rad_s,
            &inp.joint_q_go2,
            &dq_go2,
            stance,
            CONTROL_DT,
        );
        if let Some(r) = susp.as_mut() {
            r.update(&inp.joint_q_go2, &dq_go2, CONTROL_DT);
        }

        // 50 Hz: 推論。失敗は直前の指令を保持。
        if !a.hold && k % DECIMATION == 0 {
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
            // 運転者が `m` を押していたら、この tick の頭で入れ替える。
            // `hand_over` が last_action と関節目標を引き継ぐので、観測も
            // 出力も切り替えの瞬間に連続になる（歩いたまま替えられる）。
            if swap_req.swap(false, Ordering::Relaxed) {
                match ctl_alt.as_mut() {
                    Some(alt) => {
                        hand_over(&ctl, alt)?;
                        std::mem::swap(&mut ctl, alt);
                        eprintln!(
                            "policy: t={:.2}s 方策を入れ替えました -> {}\r",
                            run_start.elapsed().as_secs_f64(),
                            ctl.name()
                        );
                    }
                    None => eprintln!(
                        "policy: 2 本目が指定されていません（--model-alt PATH で渡す）\r"
                    ),
                }
            }
            // **観測にだけディザを足す**（§104/§106）。支持脚レンチが使う
            // `base.vel_world` には触れない — sim2sim の注入点と同じ量。
            let vel_body = dither.apply(
                a.odom_dither,
                world_to_body(&inp.quat_wxyz, odom.vel_world()),
            );
            match ctl.tick(&inp, cmd_applied, vel_body) {
                Ok(t) => {
                    if t.anomalies.is_empty() {
                        faults = 0;
                    } else {
                        faults += 1;
                        eprintln!("policy: 観測異常 {:?}\r", t.anomalies);
                    }
                    held = t;
                }
                Err(e) => {
                    faults += 1;
                    eprintln!("policy: 推論失敗（保持）: {e}\r");
                    held = ctl.hold();
                }
            }
            if faults >= MAX_CONSECUTIVE_FAULTS {
                // **ここも脱力する。** `--tilt-abort` の路は `send_limp()` して
                // いたが、この路は何も送らずに抜けていた —— 機体は最後の
                // LowCmd を保持し続けるので、**脚は最後の `q_des` に突っ張った
                // まま**になる（2026-11-15、§119 E.1 と同じ家系）。
                plant.send_limp()?;
                abort = Some("異常が連続したため脱力して中断しました".into());
                break 'run;
            }
        }

        // 毎周期: 支持脚レンチ τ_ff（--hold では 0）。
        let base = BaseState {
            quat_wxyz: inp.quat_wxyz,
            vel_world: odom.vel_world(),
            gyro_rad_s: inp.gyro_rad_s,
            height_m: odom.height_m(),
        };
        let tau_isaac = if a.hold {
            [0.0; 12]
        } else {
            ctl.support_torque(&base, cmd_applied, &q_isaac_meas)
        };

        // Isaac → Go2 順へ。τ_ff は学習時のトルク包絡で二重クランプ。
        let mut q_go2 = [0.0f64; 12];
        let mut kp_go2 = [0.0f64; 12];
        let mut kd_go2 = [0.0f64; 12];
        let mut tau_go2 = [0.0f64; 12];
        let hold_tick;
        let src = if a.hold {
            hold_tick = ctl.hold();
            &hold_tick
        } else {
            &held
        };
        for i in 0..12 {
            let g = ISAAC_TO_GO2[i];
            q_go2[g] = src.q_des_isaac[i];
            kp_go2[g] = src.kp_isaac[i];
            kd_go2[g] = src.kd_isaac[i];
            let dq_i = dq_go2[g];
            tau_go2[g] = dc_motor_clip(tau_isaac[i], dq_i, effort_limit_isaac(i));
        }
        plant.send_raw(&q_go2, &zeros, &kp_go2, &kd_go2, &tau_go2)?;

        // ── 追従の見張り（§119 E.5）: **誤差ではなく可動域の比** ──
        if a.track_win_s > 0.0 {
            trw.sample(&inp.joint_q_go2, &q_go2);
            if Instant::now() >= tr_deadline {
                let w = trw.close();
                if w.first_warning {
                    let (rd, rm) = (w.rd, w.rm);
                    eprintln!(
                        "policy: **指令が機体に届いていません** — {:.1} s の窓で指令の可動域 {rd:.3} rad に対して実測の可動域が {rm:.3} rad（12 関節すべて）\r",
                        a.track_win_s
                    );
                    eprintln!(
                        "policy:   線は生きている（LowState は届いている）のに脚が動かない = **機体が lowcmd を捨てている**。\r"
                    );
                    eprintln!(
                        "policy:   順に確かめる: (1) sport_mode の解除（手順 1） (2) モータが servo mode か（motor_state[*].mode） (3) lowcmd の CRC\r"
                    );
                }
                tr_deadline += Duration::from_secs_f64(a.track_win_s);
            }
        }
        tick += 1;
        let next = loop_start + Duration::from_secs_f64(CONTROL_DT * tick as f64);
        if let Some(d) = next.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }

        if status.elapsed().as_secs_f64() > 0.5 {
            eprint!(
                "\rpolicy: t={:6.1}s cmd=({:+.2},{:+.2},{:+.2}) v=({:+.2},{:+.2}) h={:.2}m tilt={:4.1}°   ",
                ctl.gait_time_s(),
                cmd_applied[0],
                cmd_applied[1],
                cmd_applied[2],
                base.vel_world[0],
                base.vel_world[1],
                base.height_m,
                tilt.to_degrees(),
            );
            if let Some(r) = susp.as_ref() {
                eprint!("\r\npolicy: {}\r", r.live_line());
            }
            // `--hold` は**観測の符号を確かめる**ための姿勢保持なので
            // （立ち上げ手順書の手順 3: 機体を手で傾け・脚を動かす）、
            // 方策が実際に見ている生の量を出す。導出した roll/pitch だけでは
            // ジャイロと関節角の符号が確かめられない。
            if a.hold {
                let q = &inp.joint_q_go2; // Go2 SDK 順 = FR, FL, RR, RL × hip/thigh/calf
                eprintln!(
                    "\r\npolicy: hold  重力方向 g=({:+.3},{:+.3},{:+.3})  \
                     ジャイロ=({:+.3},{:+.3},{:+.3}) rad/s\r\n\
                     \x20      関節角 FR({:+.2},{:+.2},{:+.2}) FL({:+.2},{:+.2},{:+.2}) \
                     RR({:+.2},{:+.2},{:+.2}) RL({:+.2},{:+.2},{:+.2}) rad\r",
                    g_b[0], g_b[1], g_b[2],
                    inp.gyro_rad_s[0], inp.gyro_rad_s[1], inp.gyro_rad_s[2],
                    q[0], q[1], q[2], q[3], q[4], q[5],
                    q[6], q[7], q[8], q[9], q[10], q[11],
                );
            }
            let _ = std::io::stderr().flush();
            status = Instant::now();
        }
        k += 1;
    }
    quit.store(true, Ordering::Relaxed);
    if let Some(r) = susp.as_ref() {
        eprintln!();
        r.print("policy");
    }

    // 観測の古さの要約（go2_rl §103 の要求に対して読む）。
    let n_age: u64 = age_hist.iter().sum();
    if n_age > 0 {
        eprintln!(
            "\npolicy: 観測の古さ（推論 {n_age} tick）: <2ms {} / <4ms {} / <10ms {} \
             / <20ms {} / >=20ms {}（最大 {:.1} ms）",
            age_hist[0], age_hist[1], age_hist[2], age_hist[3], age_hist[4], age_max_ms
        );
        eprintln!(
            "policy: LowState 新着 {poll_new}/{poll_total} 周期（{:.0} Hz 相当）、\
             機体 tick の飛び {rtick_gaps} 回・最大 {rtick_gap_max}",
            poll_new as f64 / (poll_total as f64 * CONTROL_DT).max(1e-9)
        );
        eprintln!(
            "policy: 要求（§103）= 推論 tick の古さが **20 ms 未満**（目標 4 ms 未満）。\
             40 ms 相当になると 20 cm 段差が −31 点。平滑化・雑音・欠測 30 %・\
             倍率 ±10 % は無害なので、見るのはここだけでよい"
        );
        eprintln!(
            "policy: 古さの見張り（§119 E.1）: 警告 {:.0} ms / 中止 {:.0} ms、\
             古いまま続いた事象 {stale_episodes} 回",
            a.stale_warn_ms, a.stale_abort_ms
        );
        // **この 2 行は別の問いに答える。** 上のヒストグラムは「推論 tick で
        // 観測がどれだけ古かったか」= §103 の要求そのもので、**50 Hz で
        // しか標本を取らない**。lowstate の周期が推論周期の約数だと位相が
        // 噛み合って**最良の位相しか見ない**（予行の実測: lowstate 100 Hz で
        // 最大 0.0 ms と出た。線は明らかに劣化している）。
        // **線の健康は `LowState 新着 M/N` と Hz で読む。**
        eprintln!(
            "policy: 接地（§119 E.4）: 4 脚とも非接地 {}/{poll_total} 周期\
             （{:.1} %）、最長 {:.0} ms、警告 {} 回。\
             **非接地が長いなら足裏力センサを疑う**（脚オドメトリが恒等的に 0 になる）",
            ncw.ticks,
            100.0 * ncw.ticks as f64 / (poll_total as f64).max(1.0),
            ncw.run_max_ms(),
            ncw.episodes
        );
        // **追従の見張りも必ず印字する**（§119 E.5）。「届いている」も記録に残す。
        eprintln!(
            "policy: 追従（§119 E.5）: 指令が動いた窓 {}（{:.1} s ごと）、\
             そのうち実測が動かなかった窓 {}、可動域比の最小 {}。\
             **比が 0 に近いなら機体が lowcmd を捨てている**（sport_mode / モータの mode / CRC）",
            trw.wins,
            a.track_win_s,
            trw.dead,
            trw.ratio_min_str("—（指令が動く窓が無かった。--hold なら正常）")
        );
    }

    // ── C: 伏せへランプして脱力 ──
    //
    // **2 回目の停止要求で伏せを飛ばす**（§119 E.6）。階段の上で 2.5 s かけて
    // 畳むのが危ういと運転者が判断したときの口。キーボード有効のときも、
    // `quit` が立った時点でキーボードのスレッドが raw モードを畳むので、
    // 2 回目の Ctrl-C は**信号として** install_signal_stop へ来る。
    if abort.is_none() {
        let mut hard = hard_stop.load(Ordering::Relaxed);
        if !hard {
            eprintln!(
                "\npolicy: 伏せ姿勢へ {FOLD_SECS} s でランプします\
                 （**もう一度 Ctrl-C を押すと伏せを飛ばして即脱力**）"
            );
            let cur: [f64; 12] = {
                let s = plant.last_state().ok_or("LowState がありません")?;
                core::array::from_fn(|j| s.motor_state[j].q as f64)
            };
            let fold_n = (FOLD_SECS / CONTROL_DT) as u64;
            for i in 0..fold_n {
                if hard_stop.load(Ordering::Relaxed) {
                    hard = true;
                    break;
                }
                let p = i as f64 / fold_n as f64;
                let q: [f64; 12] = core::array::from_fn(|j| (1.0 - p) * cur[j] + p * LIE_POS[j]);
                emit(&mut plant, &mut tick, loop_start, &q, 40.0, 2.0)?;
                plant.poll_state()?;
            }
            if !hard {
                for _ in 0..(0.5 / CONTROL_DT) as u64 {
                    emit(&mut plant, &mut tick, loop_start, &LIE_POS, 40.0, 2.0)?;
                }
            }
        }
        plant.send_limp()?;
        eprintln!(
            "{}",
            if hard {
                "policy: **即脱力しました**（伏せを飛ばした）"
            } else {
                "policy: 伏せて脱力しました"
            }
        );
    }

    if let Some(h) = kb {
        let _ = h.join();
    }
    match abort {
        Some(reason) => Err(format!("policy: {reason}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod dither_tests {
    use super::*;

    /// σ = 0 は**素通し**。配備で既定が off なので、bit 単位で変わらないこと。
    #[test]
    fn sigma_zero_is_bit_identical() {
        let mut d = Dither::new(1);
        let v = [0.123_456_789, -0.5, 1e-9];
        assert_eq!(d.apply(0.0, v), v);
        assert_eq!(d.apply(-1.0, v), v); // 負は素通し（parse で弾くが二重に守る）
    }

    /// 同じ種なら同じ列（走行を再現できる）。別の種なら別の列。
    #[test]
    fn stream_is_deterministic_per_seed() {
        let a: Vec<f64> = (0..8).map(|_| Dither::new(7).normal()).collect();
        assert!(a.iter().all(|x| (*x - a[0]).abs() < 1e-15));
        let mut d1 = Dither::new(7);
        let mut d2 = Dither::new(7);
        let mut d3 = Dither::new(8);
        let s1: Vec<f64> = (0..16).map(|_| d1.normal()).collect();
        let s2: Vec<f64> = (0..16).map(|_| d2.normal()).collect();
        let s3: Vec<f64> = (0..16).map(|_| d3.normal()).collect();
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
    }

    /// 種 0 でも 0 に固定されない（xorshift の退化を避けている）。
    #[test]
    fn seed_zero_is_not_degenerate() {
        let mut d = Dither::new(0);
        let v: Vec<f64> = (0..4).map(|_| d.normal()).collect();
        assert!(v.iter().any(|x| x.abs() > 1e-6), "{v:?}");
    }

    /// 平均 0・σ 1 になっていること（§106 で測ったのは白色雑音なので、
    /// 分布が合っていなければ sim の結果は移らない）。
    #[test]
    fn normal_has_unit_mean_and_variance() {
        let mut d = Dither::new(20261103);
        let n = 200_000;
        let mut sum = 0.0;
        let mut sq = 0.0;
        for _ in 0..n {
            let x = d.normal();
            sum += x;
            sq += x * x;
        }
        let mean = sum / n as f64;
        let var = sq / n as f64 - mean * mean;
        assert!(mean.abs() < 0.01, "平均 {mean}");
        assert!((var - 1.0).abs() < 0.02, "分散 {var}");
    }

    /// σ をかけた大きさが出ていること、かつ 3 要素が独立に動くこと。
    #[test]
    fn apply_scales_by_sigma_and_moves_all_three() {
        let mut d = Dither::new(42);
        let n = 100_000;
        let mut sq = [0.0f64; 3];
        for _ in 0..n {
            let v = d.apply(0.05, [0.0; 3]);
            for k in 0..3 {
                sq[k] += v[k] * v[k];
            }
        }
        for k in 0..3 {
            let sd = (sq[k] / n as f64).sqrt();
            assert!((sd - 0.05).abs() < 0.002, "要素 {k} の σ {sd}");
        }
        // 同じ tick の 3 要素が同一値ではない（1 つ引いて 3 つに使っていない）
        let v = Dither::new(5).apply(0.05, [0.0; 3]);
        assert!(v[0] != v[1] && v[1] != v[2], "{v:?}");
    }

    #[test]
    fn dither_flag_parses_and_validates() {
        let base = ["--model", "p.onnx"];
        let ok: Vec<String> = base
            .iter()
            .chain(["--odom-dither", "0.05"].iter())
            .map(|s| s.to_string())
            .collect();
        let a = parse(&ok).unwrap();
        assert_eq!(a.odom_dither, 0.05);
        assert_eq!(a.odom_dither_seed, 20261103); // 既定は固定（再現可能）

        // 既定は off（配備の既定を変えない）
        let off: Vec<String> = base.iter().map(|s| s.to_string()).collect();
        assert_eq!(parse(&off).unwrap().odom_dither, 0.0);

        // 負は弾く
        let bad: Vec<String> = base
            .iter()
            .chain(["--odom-dither", "-0.01"].iter())
            .map(|s| s.to_string())
            .collect();
        assert!(parse(&bad).is_err());

        let seeded: Vec<String> = base
            .iter()
            .chain(["--odom-dither", "0.05", "--odom-dither-seed", "99"].iter())
            .map(|s| s.to_string())
            .collect();
        assert_eq!(parse(&seeded).unwrap().odom_dither_seed, 99);
    }
}

#[cfg(test)]
mod heading_servo_tests {
    use super::*;

    fn quat_yaw(yaw: f64) -> [f64; 4] {
        [(yaw / 2.0).cos(), 0.0, 0.0, (yaw / 2.0).sin()]
    }

    #[test]
    fn yaw_round_trips_through_the_quaternion() {
        for yaw in [-3.0, -1.0, 0.0, 0.7, 2.9] {
            assert!((yaw_from_quat_wxyz(&quat_yaw(yaw)) - yaw).abs() < 1e-12);
        }
    }

    /// 親 GRU の MuJoCo バイアス（1.0 m/s で −0.12 rad/s）を DC 外乱として
    /// 与えた 1 次モデル: 15 s で方位誤差が消え、補正がバイアスに落ち着く。
    #[test]
    fn pi_cancels_a_constant_yaw_bias_through_the_rate_limit() {
        let bias = -0.12;
        let dt = 0.02;
        let mut sv = HeadingServo::new(2.0, 0.5);
        let mut yaw = 0.3;
        let mut applied = [0.0; 3];
        for _ in 0..750 {
            let target = sv.apply(yaw, [1.0, 0.0, 0.0], dt);
            applied = rate_limit_cmd(applied, target, 0.5, 0.7, dt);
            yaw += (applied[2] + bias) * dt;
        }
        assert!(sv.last_err.abs() < 0.5f64.to_radians(), "err {:.4}", sv.last_err);
        assert!((applied[2] - (-bias)).abs() < 0.01, "corr {:.4}", applied[2]);
        assert!(sv.mean_abs_corr() < 0.3);
    }

    /// 旋回指令中は補正せず、参照だけが指令を積む。旋回後に直進へ戻しても
    /// 旋回した分を戻そうとはしない。
    #[test]
    fn turning_is_never_fought() {
        let dt = 0.02;
        let mut sv = HeadingServo::new(2.0, 0.5);
        let mut yaw = 0.0;
        for _ in 0..250 {
            let t = sv.apply(yaw, [0.6, 0.0, 0.3], dt);
            assert_eq!(t[2], 0.3);
            yaw += 0.3 * dt;
        }
        let t = sv.apply(yaw, [0.6, 0.0, 0.0], dt);
        assert!(t[2].abs() < 1e-6, "corr after a tracked turn {:.4}", t[2]);
    }

    /// clip に当たっている間は積分が進まない（anti-windup）。
    #[test]
    fn integral_freezes_while_clipped() {
        let dt = 0.02;
        let mut sv = HeadingServo::new(4.0, 2.0);
        // 参照 0、ヨーが 0.5 rad ずれたまま動かない（方策が応答しない状況）。
        let _ = sv.apply(0.0, [0.5, 0.0, 0.0], dt);
        for _ in 0..200 {
            let t = sv.apply(0.5, [0.5, 0.0, 0.0], dt);
            assert!((t[2] - (-0.30)).abs() < 1e-9);
        }
        let frozen = sv.integral;
        for _ in 0..200 {
            let _ = sv.apply(0.5, [0.5, 0.0, 0.0], dt);
        }
        assert!((sv.integral - frozen).abs() < 1e-12);
    }

    /// 大きなずれ（>45°）と停止→移動の操作開始は参照を張り直す。
    #[test]
    fn reference_resets_on_large_error_and_on_move_start() {
        let dt = 0.02;
        let mut sv = HeadingServo::new(2.0, 0.5);
        let _ = sv.apply(0.0, [0.3, 0.0, 0.0], dt);
        let t = sv.apply(1.0, [0.3, 0.0, 0.0], dt);
        assert!(t[2].abs() < 1e-9, "large error must reset, got corr {:.3}", t[2]);
        // 停止中に誰かが機体を回した → 再び前進を指示した時点のヨーが参照。
        let _ = sv.apply(1.0, [0.0, 0.0, 0.0], dt);
        let _ = sv.apply(1.3, [0.0, 0.0, 0.0], dt);
        let t = sv.apply(1.3, [0.3, 0.0, 0.0], dt);
        assert!(t[2].abs() < 1e-9, "move start must reset, got corr {:.3}", t[2]);
    }

    /// 静止中は yaw が漂っても補正しない（実機 IMU の yaw はジャイロ積分）。
    #[test]
    fn standing_never_corrects_even_if_yaw_drifts() {
        let dt = 0.02;
        let mut sv = HeadingServo::new(2.0, 0.5);
        let mut yaw = 0.0;
        for _ in 0..500 {
            yaw += 0.01 * dt; // 0.57 °/s の見かけのドリフト
            let t = sv.apply(yaw, [0.0, 0.0, 0.0], dt);
            assert_eq!(t[2], 0.0);
        }
        assert_eq!(sv.mean_abs_corr(), 0.0);
    }

    /// 見張りの 3 つの摘み（§119 E.1 / E.4 / E.5）。既定は有効で、
    /// **0 で旧い挙動に戻せる**こと（= 逃げ道があること）を固定する。
    #[test]
    fn sim_fault_is_off_by_default_and_only_accepted_with_sim() {
        let ok = |args: &[&str]| -> Args {
            let v: Vec<String> = args.iter().map(|s| s.to_string()).collect();
            parse(&v).expect("parse")
        };
        assert_eq!(ok(&["--model", "p.onnx"]).sim_fault, None);
        assert_eq!(
            ok(&["--model", "p.onnx", "--sim-fault", "contacts@5"]).sim_fault,
            Some((SimFault::Contacts, 5.0))
        );
        assert_eq!(
            ok(&["--model", "p.onnx", "--sim-fault", "lowcmd@0.5"]).sim_fault,
            Some((SimFault::LowCmd, 0.5))
        );
        // **形の誤りは落とす**（黙って無効にしない）。
        assert_eq!(
            ok(&["--model", "p.onnx", "--sim-fault", "echo@1"]).sim_fault,
            Some((SimFault::Echo, 1.0))
        );
        for bad in ["contacts", "contacts@", "freeze@5", "contacts@-1", "@5"] {
            let v: Vec<String> = ["--model", "p.onnx", "--sim-fault", bad]
                .iter()
                .map(|s| s.to_string())
                .collect();
            assert!(parse(&v).is_err(), "{bad} は落ちるべき");
        }
        // **実機の経路では受け付けない**（§119 E.15）。黙って無視されると
        // 「注入したつもりで健全な走行を見ている」になる。
        let v: Vec<String> = ["policy", "--model", "p.onnx", "--sim-fault", "contacts@5"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let e = run(&v[1..]).expect_err("--sim のない --sim-fault は落ちる");
        assert!(e.contains("--sim 専用"), "{e}");
    }

    #[test]
    fn the_three_watchdog_knobs_default_on_and_zero_disables() {
        let ok = |args: &[&str]| -> Args {
            let v: Vec<String> = args.iter().map(|s| s.to_string()).collect();
            parse(&v).expect("parse")
        };
        let d = ok(&["--model", "p.onnx"]);
        assert_eq!(d.stale_warn_ms, STALE_WARN_MS_DEFAULT);
        assert_eq!(d.stale_abort_ms, STALE_ABORT_MS_DEFAULT);
        assert_eq!(d.no_contact_warn_ms, NO_CONTACT_WARN_MS_DEFAULT);
        assert_eq!(d.track_win_s, TRACK_WIN_S_DEFAULT);
        let off = ok(&[
            "--model",
            "p.onnx",
            "--state-stale-warn-ms",
            "0",
            "--state-stale-abort-ms",
            "0",
            "--no-contact-warn-ms",
            "0",
            "--track-win-s",
            "0",
        ]);
        assert_eq!(off.stale_warn_ms, 0.0);
        assert_eq!(off.stale_abort_ms, 0.0);
        assert_eq!(off.no_contact_warn_ms, 0.0);
        assert_eq!(off.track_win_s, 0.0);
        for k in [
            "--state-stale-warn-ms",
            "--state-stale-abort-ms",
            "--no-contact-warn-ms",
            "--track-win-s",
        ] {
            let bad: Vec<String> = ["--model", "p.onnx", k, "-1"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            assert!(parse(&bad).is_err(), "{k} は負を拒むべき");
        }
    }

    #[test]
    fn heading_hold_flag_parses_and_validates() {
        let ok: Vec<String> = ["--model", "p.onnx", "--heading-hold", "2.0", "0.5"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(parse(&ok).unwrap().heading_hold, Some((2.0, 0.5)));
        let bad: Vec<String> = ["--model", "p.onnx", "--heading-hold", "0", "0"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(parse(&bad).is_err());
    }
}

#[cfg(test)]
mod stance_tests {
    use super::*;

    fn parse_ok(args: &[&str]) -> Args {
        let v: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        parse(&v).expect("parse")
    }

    /// Without a height flag the deploy standard is unchanged: 0.30 m, yaw 2.0.
    #[test]
    fn default_is_the_h30_standard() {
        let a = parse_ok(&["--model", "p.onnx"]);
        assert_eq!(a.cfg.body_height, Some(0.30));
        assert_eq!(a.cfg.yaw_stride_gain, Some(2.0));
    }

    /// --body-height recalibrates the yaw gain; the policy over-tracks yaw
    /// when crouched if it does not (133% at 0.21 m).
    #[test]
    fn body_height_recalibrates_the_yaw_gain() {
        let a = parse_ok(&["--model", "p.onnx", "--body-height", "0.24"]);
        assert_eq!(a.cfg.body_height, Some(0.24));
        assert!((a.cfg.yaw_stride_gain.unwrap() - 1.733).abs() < 1e-3);
        assert_eq!(a.cfg.stride_gain, 1.55);
    }

    /// --low-stance is the recommended 0.22 m configuration.
    #[test]
    fn low_stance_is_022() {
        let a = parse_ok(&["--model", "p.onnx", "--low-stance"]);
        assert_eq!(a.cfg.body_height, Some(0.22));
        assert!((a.cfg.yaw_stride_gain.unwrap() - 1.644).abs() < 1e-3);
    }

    /// An explicit --yaw-stride-gain wins over the schedule, in EITHER order.
    #[test]
    fn explicit_yaw_gain_wins_whatever_the_order() {
        for args in [
            vec![
                "--model",
                "p.onnx",
                "--body-height",
                "0.24",
                "--yaw-stride-gain",
                "2.0",
            ],
            vec![
                "--model",
                "p.onnx",
                "--yaw-stride-gain",
                "2.0",
                "--body-height",
                "0.24",
            ],
        ] {
            let a = parse_ok(&args);
            assert_eq!(a.cfg.body_height, Some(0.24), "{args:?}");
            assert_eq!(a.cfg.yaw_stride_gain, Some(2.0), "{args:?}");
        }
    }

    /// The estimator bias defaults to off and is passed through verbatim.
    #[test]
    fn estimator_bias_defaults_off_and_parses() {
        assert_eq!(parse_ok(&["--model", "p.onnx"]).estimator_vx_bias, 0.0);
        assert_eq!(
            parse_ok(&["--model", "p.onnx", "--estimator-bias", "0.069"]).estimator_vx_bias,
            0.069
        );
    }

    /// `--estimator-bias` は**GRU 以外では黙って無視されていた**（§119 E.17）。
    ///
    /// 門は [`check_contract_flags`] にあり、**実機と sim の両方から呼ばれる**。
    /// 当てるのは (1) 3 つの旗すべてがこの関数の中にあること、(2) 呼ぶ側が
    /// 2 つあること —— **複製に 3 つめを足して片方に落とした**のが元の瑕疵
    /// なので、落ちていないことを機械で当てる（§119 E.7 の「置いた場所では
    /// 故障が起きない」）。
    #[test]
    fn contract_flag_guards_live_in_one_place_and_are_called_from_both() {
        let own = include_str!("policy.rs");
        let sim = include_str!("policy_sim.rs");
        let i = own
            .find("pub(crate) fn check_contract_flags")
            .expect("check_contract_flags が無い");
        let body = &own[i..i + 1400];
        for flag in [
            "a.odom_calibrated",
            "a.estimator.is_some()",
            "a.estimator_vx_bias != 0.0",
        ] {
            assert!(body.contains(flag), "{flag} の門が 1 箇所に入っていない");
        }
        assert!(
            body.contains("黙って無視される"),
            "門の文言が「黙って無視される」を名指ししていない"
        );
        // **呼ぶ側は 2 つ**。片方しか呼んでいなければ複製に戻っている。
        //
        // **試験そのものを数に入れない** —— この試験は `policy.rs` の中にあって
        // 呼び出しの文字列を literal で持つので、ファイル全体を数えると
        // **自分を数えて必ず通る**（§119 E.5 の「偶然通る検査」の型）。
        // そこで試験 mod の手前までに切ってから数える。
        let code = &own[..own.find("mod dither_tests").expect("試験 mod の境界が無い")];
        assert_eq!(
            code.matches("check_contract_flags(&a, &ctl)?").count(),
            1,
            "実機の経路が門を呼んでいない"
        );
        assert_eq!(
            sim.matches("check_contract_flags(a, &ctl)?").count(),
            1,
            "sim の経路が門を呼んでいない"
        );
        // 複製が残っていないこと（sim 側に生の条件が残れば次の旗で分かれる）
        for flag in ["a.odom_calibrated &&", "a.estimator.is_some() &&"] {
            assert!(
                !sim.contains(flag),
                "sim 側に門の複製が残っている: {flag}"
            );
        }
    }

    /// Heights outside the measured range are clamped, never extrapolated:
    /// below 0.21 m the speed envelope breaks down.
    #[test]
    fn out_of_range_height_is_clamped() {
        assert_eq!(
            parse_ok(&["--model", "p.onnx", "--body-height", "0.15"])
                .cfg
                .body_height,
            Some(0.21)
        );
        assert_eq!(
            parse_ok(&["--model", "p.onnx", "--body-height", "0.40"])
                .cfg
                .body_height,
            Some(0.31)
        );
    }
}
