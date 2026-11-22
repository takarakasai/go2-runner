# go2-runner

Unitree Go2 を **misa-runner** で動かす実行ファイル。モデルベース
（quadruped-gait の歩容 + WBC）と RL ベース（**misa-policy-runner** の
MIT モード方策）の両方を 1 本で持つ。namiashi-runner2 / hayaashi-runner と
同じ「薄い main + 機体固有 Backend」の形。

```
機体固有のもの:
  robots/go2.toml        プロファイル（kind = "ros2"、mit_gains、歩容の包絡）
  models/unitree_go2     go2.misa とメッシュ（go2-gait-runner から複製）
  src/go2_plant.rs       rt/lowcmd / rt/lowstate の DDS ブリッジ（misa Plant）
  src/backend.rs         Go2Backend（run/stance/bridge に差さる）+ sport_mode 解除
  src/policy.rs          RL 方策の 500 Hz ループ（50 Hz 推論 + 毎周期 τ_ff）
  src/estimator.rs       支持脚レンチ用の脚オドメトリ（高さ・世界系速度）
```

## モデルベース（misa-runner のサブコマンドそのまま）

```bash
cargo run -- check --robot robots/go2.toml          # 設定とモデルの検証
cargo run -- dump  --robot robots/go2.toml --gait trot --vx 0.1
cargo run --features sim -- sim --robot robots/go2.toml --pilot keys   # MuJoCo
GO2_IFACE=eth0 cargo run -- run --robot robots/go2.toml --pilot keys   # 実機
```

- Backend が呼ばれるのは `kind = "ros2"` のとき（misa-runner の仕様）。
  Go2 の低レベルは素の CycloneDDS なので分類として正しい。
- **NIC は `GO2_IFACE` 環境変数**（プロファイルに置き場が無い）。
- sport_mode は接続時に自動解除。`GO2_NO_RELEASE=1` で抑止。
- 位置指令は `[hardware.mit_gains]` の kp/kd で MIT に写る。**実機の歩容は
  未検証** — まず `dump` → `sim` → 吊り上げた状態の `run` の順で。

## RL ベース（`policy` サブコマンド）

```bash
GO2_IFACE=eth0 cargo run --release -- policy \
  --model /path/to/go2_rl/logs/rsl_rl/go2_mit_natural_h30/<run>/exported/policy.onnx
```

Natural 契約（go2_rl `doc/mit_natural.md`）を misa-policy-runner が実装:
50 Hz 推論 + 500 Hz MIT（q_ref/Kp/Kd）+ 毎周期の支持脚レンチ τ_ff。
既定は **NaturalH30 標準**（stride 1.55 / yaw 2.0 / height 0.30 m）。
チェックポイントを替えるときは `--stride-gain / --yaw-stride-gain /
--body-height を学習時の値に合わせる**こと（違っても歩く。悪く。
エラーは出ない）。

- `--hold`: 方策を走らせず既定姿勢を保持し観測だけ表示（符号の実機確認）。
- W/S = vx、A/D = wz、R/F = vy、Space = 停止、q/Esc = 伏せて終了。
- 安全側: 観測異常・推論失敗は直前指令の保持（10 連続で中断）、
  傾き 35° で即脱力。終了は常に伏せ姿勢へのランプ経由。

## RL ポリシーを MuJoCo で回す（`policy --sim` + articara 可視化）

実機と**同じ** NaturalController・脚オドメトリ・デコードを MuJoCo
（misa-plant-mujoco、物理 2 ms × 10 = 50 Hz 推論）で閉ループにする。
articara へは planned（指令、ゴースト）と measured（MuJoCo 実測）の
2 ストリームを Zenoh で配信する。

```bash
# 端末 1: シミュレーション + キーボード操縦 + 配信
./scripts/policy_sim.sh            # 既定 = NaturalH30 標準チェックポイント

# 端末 2: articara（viz 付きビルド）でモデルを開いて購読
cd ../articara
MUJOCO_DYNAMIC_LINK_DIR=$HOME/.mujoco/mujoco-3.8.0/lib \
  cargo run --release --features viz -- --model ../go2-runner/models/unitree_go2/go2.misa
#   GUI の「Live feed (Zenoh)」ウィンドウ:
#   キーは既定のまま（go2/gait/planned / go2/gait/measured）、
#   topology = Connect、endpoint = tcp/127.0.0.1:7447 で Subscribe を ON
```

キー: W/S = 前後、A/D = 旋回、R/F = 横、Space = 停止、q/Esc = 終了。
ヘッドレス検証は `--no-keyboard --duration S --vx V`（実測 2026-09-12:
vx 0.12 指令で 10 s に +1.10 m、高さ 0.298 m 維持、転倒なし —
Python `sim2sim_mit_go2_mujoco.py --natural-walk` と同等の挙動）。

## 実機なしで手順 1〜3 を予行する（`go2-fake-robot`）

実機の立ち上げ手順のうち、吊り（手順 4・5）は `policy --sim --suspend` で
予行してある。**DDS の線そのもの（手順 1・2・3）は予行できていなかった** ——
初接続の日に `rt/lowstate` が届かなかったとき、原因が「配線 / iface /
sport_mode」なのか「こちらのコード」なのかをその場で切り分けられない。

`go2-fake-robot` は**線の上で Go2 の役をする**。関節は `q_des` を 1 次遅れで
追うだけで、**実機の模型ではない**（重力も接触も剛体も無い）。確かめられるのは
こちら側だけ: topic 名・QoS・12 関節の並び・IMU の符号・診断の出方。

```bash
# **`cargo build --release --no-default-features` を直に叩かないこと。**
# 既定の target に建つと、評価系が使う sim つきの実行ファイルを**黙って上書き
# する**（§119 E.20）。実機構成は `target-nodefault/` に建てる。
./scripts/build.sh dds                             # 2 本とも出る
B=target-nodefault/release
export LD_LIBRARY_PATH=$(dirname $(find $B -name libddsc.so.0 | head -1))

# 端末 A（ロボットの役）        # 端末 B（いつもの go2-run）
./$B/go2-fake-robot --iface lo
GO2_IFACE=lo ./$B/go2-run --robot robots/go2.toml bridge
GO2_IFACE=lo ./$B/go2-run policy --model $M --hold --no-release
```

> **`--iface lo` を明示する。** 既定の経路（このホストでは wifi）だと
> 同一ホストの 2 participant が噛み合わず、`bridge` は実機と**同じ文言**で
> 「`待機: LowState が届きません（iface / 192.168.123.x / 配線を確認）`」と
> 出る。CycloneDDS の 1 行
> `selected interface "lo" is not multicast-capable: disabling multicast`
> が出ていれば線は生きている。**この文言は「配線」とは限らない** ——
> **選んだ NIC の multicast** でも同じ文言になる。

主な旗:

| 旗 | 何が確かめられるか |
|---|---|
| `--fingerprint` | 関節 g に `q = 0.01*(g+1)` を流す。受け側が `FR(0.01,0.02,0.03) FL(0.04..) RR(0.07..) RL(0.10..)` と出せば **12 関節の並びは正しい** |
| `--pitch <deg>` / `--roll <deg>` | IMU の符号。`g_body = (sin p, −sin r·cos p, −cos r·cos p)` と一致するか |
| `--drop-after <s>` | **途切れたときの振る舞い**（下の「まだやっていないこと」参照） |
| `--freeze` | lowcmd を無視して伏せ姿勢のまま流す |
| `--dead-joint <0-11>` | 関節 1 本が指令に従わない（`lost` を数え、`mode` 0）。**`GO2_TRACE_LEGS=1` の可動域比 0.00 で見える** |
| `--no-foot-force` | 足裏力を常に 0（接地判定が死ぬ）。**脚オドメトリが恒等的に 0 を出す** |
| `--rate <Hz>` | lowstate の周期を落とす。**200 Hz までが道具の有効範囲**（それ以下は `dq` が非物理になり `joint_vel_out_of_range` を踏む） |
| `--layout` | `size_of::<LowState>()` などを出して終わる（CRC の検算用） |
| `--require-crc` | **CRC が合わない lowcmd を捨てる**（機体の実際の振る舞い）。予行の実測は **6420/6420 一致** = こちらの CRC は線を渡っても通る（下記） |
| `--bad-crc` | lowstate の CRC を壊す。**受け側は見ていないし、見られない**（下記） |

**配備の経路には入らない** —— `go2-run` は `fake_robot.rs` を参照していない。

## ビルドの注意

- `libddsc.so.0`（CycloneDDS）は cyclonedds-sys がビルドし、`cargo run` は
  パスを自動設定する。バイナリを直接叩くときは
  `LD_LIBRARY_PATH=target/<profile>/build/cyclonedds-sys-*/out` を通す。
- misa-policy-runner は**まだ path 依存**（`../misa-policy-runner` に
  チェックアウトを置く）。公開したら git 依存へ。
- rustc 1.94 では `cargo update kstring@2.0.4 --precise 2.0.2` が要る
  （Cargo.lock に記録済み）。

## まだやっていないこと

- 実機での歩容/WBC・policy の実走（MuJoCo 閉ループまでは検証済み）。
  実機手順: `check` → `bridge`（受信確認）→ `policy --hold`（観測符号）
  → 吊って `policy` → 接地。**手順 1〜3 は `go2-fake-robot` で予行済み**
  （上記。2026-11-15）。
- misa-runner にコントローラ差し込み口（seam）が入ったら統合（下記）。

### 予行で見つけて直した穴（2026-11-15）

- **`policy` が lowstate の途切れで止まらなかった** —— 500 Hz の輪は
  `state_age() > 20 ms` で `faults += 1` するのに、50 Hz の推論が成功すると
  `faults = 0` に戻す（古い観測は**数値としては正常**なので推論は成功し
  続ける）。推論は 10 tick ごとなので `faults` は 10 に届く前に必ず戻され、
  **古さだけでは `MAX_CONSECUTIVE_FAULTS = 10` に到達できなかった**。
  実測: 12 s の走行で推論 601 tick 中 475 が 20 ms 超、**最大 9508 ms
  （9.5 秒前の観測）でも中断しない** = 実機なら線が抜けた後も 500 Hz で
  脚を駆動し続ける。
  → **古さ専用の見張りを `faults` と別に持たせた**:
  `--state-stale-warn-ms`（既定 100、1 回だけ警告）/
  `--state-stale-abort-ms`（既定 500、**脱力して中断**。0 で無効）。
  実測で 102 ms で警告・502 ms で中断、健全な走行では事象 0 回。
- **「異常が連続した」中止路が脱力していなかった** —— `--tilt-abort` の路は
  `send_limp()` していたが、こちらは何も送らずに抜けていた。機体は最後の
  LowCmd を保持するので**脚は最後の `q_des` に突っ張ったまま**になる。
  揃えて脱力させた。
- **生バイトの CRC は受け側で当て直せない。** ただし理由は
  **「成立しない」であって「必ず失敗する」ではない**（2026-11-15 に
  機序を訂正した。下の 2 件目を参照）。

  ```
                      中身    size_of   詰め物
  LowState            1050     1180      130   （MotorState 6×20 + IMU 3 + 5）
  LowCmd               749      812       63   （MotorCmd 3×20 + 3）
  ```

  CRC は `#[repr(C)]` の生バイト全部にかかる。生成された `CdrDeserialize`
  は `Ok(Self { field: ... })` の構造体リテラルなので**受け側の詰め物は
  未初期化**で、生バイトに当てた CRC は**線に載っているバイトの関数には
  ならない**。実測はその通り**両方向に出た**:

  - `LowState` を受けて生 CRC を当てたら、正しい lowstate で**必ず不一致**。
  - `LowCmd` を受けて生 CRC を当てたら、**6420/6420 一致**（詰め物が偶然
    0 だった）。

  → **偶然通る検査は、必ず落ちる検査より悪い**（動いているように見える）。
  **こちらが送る CRC が機体で通るのは `init_lowcmd()` の
  `core::mem::zeroed()` が詰め物を 0 に固定しているから**で、あれは衛生では
  なく**効いている仕掛け**。→ **並びの検査は CRC ではなく能動的に**
  （`go2-fake-robot --fingerprint`）。
- **CRC を正しく当て直すには、受け側で器を `zeroed()` してから欄ごとに
  写す**（`go2-fake-robot` の `lowcmd_crc_check`）。これで
  `init_lowcmd()` と**同じ器**になる。実測 **6420/6420 一致** ——
  **こちらの lowcmd の CRC は線を渡っても機体の立場で通る**。
  だから初接続で脚が動かないとき、**原因としての CRC は最後に疑う**
  （疑う順は sport_mode → モータの mode → CRC）。
- **指令が機体に届かなくても、見張りは全部緑のまま走り切った** ——
  `--freeze`（= 機体が lowcmd を全部捨てている状態）で 8 s 走らせると
  古さの見張り 0 回・接地 0.0 %・`LowState 新着` 500 Hz。唯一の手がかりは
  `v=(+0.00,+0.00)` と `h=0.09m` で、**どちらも別の故障（足裏力の死・静止）
  と同じ見え方**。
  → **追従の見張り**を足した（`--track-win-s`、既定 1.0 s、0 で無効。
  警告のみ）。**誤差ではなく可動域の比で見る** —— 追従誤差に閾値を置くと
  誤爆する（階段では `|q_des − q|` が 4 rad 規模まで出るのが正常）。
  窓の中で「指令の可動域 > 0.10 rad かつ実測の可動域 < 0.02 rad
  （12 関節すべて）」なら 1 回だけ警告する。実測: 健全 = 可動域比 0.68 で
  無言、捨てられた = 1 s で警告・比 0.00、`--hold` = 窓が立たず無言、
  **関節 1 本の死では鳴らない**（0.57。あれは `GO2_TRACE_LEGS=1` の仕事）。
- **足裏力が死ぬと脚オドメトリが恒等的に 0 を出すのに、誰も言わなかった**
  —— 盲目段差の契約は歩容計画を持たないので接地マスクを足裏力から作る。
  センサが常に 0 だと接地脚が無くなり、観測 48 に入っている胴体速度が
  **歩いている間ずっと 0** になる（劣化ではなく 0）。
  → `--no-contact-warn-ms`（既定 300、**警告のみ**）と、走行の終わりに必ず
  出る「接地」行（4 脚とも非接地だった周期の % と最長）。
  **中断はしない** —— 4 脚非接地は転倒中にも起きるので、行動は運転者の判断。
- **古さのヒストグラムは位相で嘘をつく** —— あれは「推論 tick で観測が
  どれだけ古かったか」= §103 の要求そのものを測るので **50 Hz でしか標本を
  取らない**。lowstate の周期が推論周期（20 ms）の約数だと位相が噛み合って
  **最良の位相しか見ない**（予行の実測: lowstate 100 Hz で**最大 0.0 ms** と
  出た。線は明らかに劣化している）。**線の健康は `LowState 新着 M/N` と
  Hz で読む** —— 2 行は別の問いに答えている。

**まだやっていないこと（続き）**: misa-runner にコントローラ差し込み口
（seam）が入ったら、`policy` の自前ループを `run` 系へ統合する。

## 別 PC での立ち上げ（依存の用意）

```bash
git clone git@github.com:takarakasai/go2-runner.git && cd go2-runner
./scripts/build.sh dds                # 実機のみ（MuJoCo 不要）→ target-nodefault/
./scripts/build.sh sim                # MuJoCo 閉ループつき（--features sim）→ target/
```

**建てる口は `scripts/build.sh` 1 つにしてある**（§119 E.20）。feature の違う
2 つのビルドが `target/release/go2-run` を取り合うと、**見張りを丸ごと欠いた
実行ファイルが「現行」として走る**（§119 E.6 で 12 日前の版が走り、症状は
「出力の行が消える」だけだった）。規約は `.gitignore` にだけ書いてあって
**文書にも script にも 1 度も出てこなかった** —— 2026-11-22 に 2 度踏んだので
口を 1 つにした。`--gate <ONNX>` を付けると建てた直後に門 7 まで当てる。
`scripts/build_sim.sh` は MuJoCo の置き場を探す中身で、`build.sh sim` が委譲する。

依存はすべて git（misa-runner / misa-policy-runner / articara /
unitree-sdk-rs）なので、隣にチェックアウトを置く必要は無い。
misa-policy-runner を更新したときは
`cargo update -p misa-policy-runner` で Cargo.lock を進める。

### 受動粘性の既定は 0.1（Unitree 公式値）

`policy --sim` は go2.misa を読むが、その `damping = 2.0` は MuJoCo
Menagerie 由来の保守値で、**Unitree 公式の MuJoCo モデル**
（[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) の
`unitree_robots/go2/go2.xml`）は `damping = 0.1`。armature 0.01 /
frictionloss 0.2 / ctrlrange 23.7・45.43 / cone elliptic / impratio 100 は
両者一致で、この 1 点だけ 20 倍違う。学習側（Isaac）も受動粘性ゼロなので、
**既定をメーカー値 0.1 に寄せた**（起動時に「受動粘性を 0.1 に差し替えました」
と出る）。Menagerie の保守値で頑健性を見たいときは `--joint-damping 2.0`。

これにより Pure 契約の到達速度が上がったので、`|vx|` の自動上限（0.6）は
粘性を下げているときは掛からない。

```bash
./scripts/policy_sim.sh <policy.onnx>                    # 粘性 0.1（既定）
./scripts/policy_sim.sh <policy.onnx> --joint-damping 2.0 # 従来の悲観プラント
```

`build_sim.sh` は MuJoCo 3.8.0 を `MUJOCO_DYNAMIC_LINK_DIR` →
`$MUJOCO_HOME/lib` → `~/.mujoco/mujoco-3.8.0/lib` の順で探し、**どこにも無ければ
`sim-autodownload` feature で `~/.mujoco` へ自動ダウンロードして**ビルドする
（要ネットワーク、約 5 MB）。`cargo build --features sim` を直に叩くと
mujoco-rs のビルドスクリプトが置き場を見つけられず
`failed to run custom build command for mujoco-rs` で落ちるので、sim を使う
ときはこのスクリプト経由にするか `MUJOCO_DYNAMIC_LINK_DIR` を自分で export する。

学習済み ONNX はリポジトリに入っていないので別途コピーする
（`~/work/dp/go2_rl/logs/rsl_rl/<実験名>/<run>/exported/policy.onnx`）。
引数を省いたときの既定は下の**推奨チェックポイント**で、置き場は
`GO2_POLICY` でも上書きできる。見つからなければ起動前に止まる。

### viz のポートが埋まっているとき

`--viz-endpoint` は **go2-run 側が待ち受ける**エンドポイントなので、その
ポートが空いている必要がある（articara は Connect 側）。埋まっていると
起動時に原因と逃げ道つきで止まる。掴んでいる相手は

```bash
ss -tlnp | grep 7447        # または lsof -i :7447
```

で判る（`ps aux | grep 7447` ではポート番号はプロセス名に出ないので見つからない）。
よくあるのは **ROS 2 の rmw_zenoh ルータ `rmw_zenohd`**（7447 は zenoh ルータの
既定ポート。ROS 2 を使うなら止めずに別番号へ逃がす）、前回の go2-run の残り、
articara の Live feed を Listen 側にしている。別番号で逃げるなら:

```bash
GO2_VIZ_ENDPOINT=tcp/127.0.0.1:7448 ./scripts/policy_sim.sh   # articara 側も 7448 に
```

### テレオペで前進すると転ぶとき

**粘性 2.0 のまま**（`--joint-damping 2.0`）だと go2.misa は出せる速度が低い。
実測（Pure 契約 Rival、2026-09-13）:

| 指令 vx | 粘性 2.0 の go2.misa |
|---|---|
| 0.3 | 真値 0.20 m/s、安定 |
| 0.6 | 真値 0.46 m/s、安定（横流れあり） |
| 0.7 | 歩くが横に大きく流れる |
| 0.8 以上 | 転倒 |

そのため粘性を下げていないときだけ **|vx| を 0.6 に自動で抑える**（Pure 契約の
ように学習域がそれより広い場合のみ。起動時にその旨を表示する）。変更・解除は
`--vx-max V`。実機側では抑えない。Natural H30 契約は学習域自体が 0.16 なので
影響しない。

**既定（粘性 0.1）ではこの制限は掛からず、上限まで出る。** 推奨
チェックポイント Grip2 の実測（go2.misa、粘性 0.1、12 s、`--no-keyboard`）:

| 指令 vx | Grip2 v̄x 体系（オドメトリ） | 体系 v̄y | ω̄z | 世界系 y 変位 |
|---|---|---|---|---|
| 0.6 | 0.636（0.538） | +0.002 | −0.031 | −1.46 m |
| 0.8 | **0.831**（0.731） | +0.006 | −0.043 | −2.41 m |
| 1.0 | **1.023**（0.917） | +0.012 | −0.053 | −3.36 m |

いずれも転倒せず、傾きは |roll| 1.9° / |pitch| 1.7° 以内。その場旋回
（wz 0.8）は 12 s で変位 0.02 m = **本当にその場**、横移動（vy 0.2）は
12 s で 2.29 m = 0.19 m/s。

**「横流れ」は横移動ではなくヨー流れだった**（2026-09-20 に測り直し）。この表の
旧版は世界系の平均速度と y 変位で書かれており、方策がヨーに流れて円弧を描くと
前進が過小・横が過大に出る。体座標系で測ると **v̄y は最大でも +0.012 m/s** で、
残っているのは ω̄z −0.03〜−0.05 rad/s のヨーバイアス。前進も 0.957 →
**1.023 m/s（102 %）**に上がる。旧版の「Grip2 は Rival より横流れが半分」も
実体は「ヨー流れが半分」で、Rival 側は測り直していない。

オドメトリが真値より 10〜25 % 低いのは接地足の滑りによる系統的な過小評価で、
これが 76 入力方策の 74〜76 番目に入る。Grip2 はこの誤差も Rival より小さい。

原因の切り分け記録:

- **受動粘性は主因ではない。** `--joint-damping` で 2.0 / 0.5 / 0.2 / 0.1 と
  下げても cmd 1.0 では 1〜3 s で転倒した（go2.misa の 2.0 は MuJoCo
  Menagerie 由来の保守値で、実機 Go2 が 2.5 m/s 以上出る事実とは両立しない
  が、ここでの限界を決めているのはこれではない）。
- **接触モデルは効いた。** 既定の `pyramidal` / `impratio = 1` では接地足が
  滑る（misa-plant-mujoco の `SimOptions::impratio` のコメントどおり）。
  Python 参照と同じ `cone = elliptic` / `impratio = 100` / 足摩擦
  `0.8 0.02 0.01` に合わせたところ、Natural H30 の速度追従が 112 % → 101〜
  103 %、横流れが −0.12 m → +0.01 m（12 s）になり Python 側の数値と一致した。
  `--impratio` / `--cone` / `--friction` で触れる。

  **指令のレート制限（2026-09-20 追加）**: 学習側は全ての指令変化を
  0.5 m/s² / 0.7 rad/s² で制限しているので、ランタイムも既定で同じ制限を
  掛ける（`--cmd-accel` / `--cmd-yaw-accel`、0 で無効）。これが無いと数字キーや
  `--vx 1.0` が 1 tick で飛び、**GRU 親は 0→0.9 で 1.31 s、0→1.0 で 0.83 s で
  転倒**していた。制限を入れると同じ ONNX が 1.0 → 1.010 m/s（101 %）、
  1.2 → 1.185 m/s（99 %）で 15 s 走る。Isaac では同じステップでも 64/64 生存
  するので、これは学習器では見えない転移側の穴（go2_rl
  `doc/gru_command_step_transfer_20260921.md`）。

  **`--friction` は 2026-09-20 まで足に届いていなかった**（μ 0.1 と 0.8 で
  軌跡がビット単位で一致する、という形で出た）。`SimOptions::friction` は
  MJCF の `<default><geom friction=…/>` にしか入らないのに、go2.misa の足
  geom は `friction = [0.8, 0.02, 0.01]` を明示したうえ `priority = 1` を
  持つため、per-geom 値が `<default>` を上書きし接触ペアの摩擦を単独で決める。
  いまは `--friction` が一時 .misa 側の slide 成分（4 面）を書き換える。
  **これ以前に Rust sim で取った摩擦スイープの結果は無効**（.misa の 0.8 で
  測っていたことになる）。Python 参照プラント側の摩擦知見は影響を受けない。
- 1 m/s は**実機で確認する話**。Python 参照プラント（現実的な粘性）では同じ
  ONNX が 1.04 m/s を出している（go2_rl `doc/mit_pure.md`）。

## Pure 契約（ネットワークのみ）

`policy` / `policy --sim` は **ONNX のグラフ形状で契約を自動判別**する。
まず入力の**本数**、次に幅を見る:

| 入力 | 契約 | ランタイムが持つもの |
|---|---|---|
| 1 本 × 39 | Natural | リファレンス軌道 + IK + 残差 + 30 ms フィルタ + τ_ff |
| 1 本 × 73 | Pure | ネットワーク + アフィンデコードのみ（前回行動を帰還） |
| 1 本 × 76 | Pure + 体速度 | 上に体座標系の速度推定（脚オドメトリ）を追加入力 |
| 2 本 × (76, 128) | GRU | 上に**隠れ状態**と**凍結速度推定器**（下記） |

**幅だけで Pure76 と GRU を見分けてはいけない** — どちらも観測 76 で、隠れ
状態・速度の出どころ・指令域がまるごと違う。だから判別は入力の本数から入る。

Pure 契約では τ_ff は送らず（ゼロ）、既定姿勢は 0.30 m のしゃがみ、指令域は
vx ∈ [−0.16, 1.0] / vy ±0.30 / wz ±0.80 にクランプされる（`clamp_pure_cmd`。
これは**契約ではなく推奨チェックポイントの学習域**で、ONNX 側にメタ情報は
無い）。脚オドメトリの接地マスクは歩容計画が無いので足裏力センサ（実機）/
接触センサ（sim）で測る。

### 推奨チェックポイント: Grip2（既定）

```bash
./scripts/policy_sim.sh    # 引数なしで Grip2 を読む
```

`go2_rl/logs/rsl_rl/go2_mit_pure_vel_grip2/2026-09-14_00-12-30_grip2_norm/exported/policy.onnx`
（76 入力 / 36 出力、パリティ 1.9e-6）。Python 参照プラント（Unitree 公式値の
粘性 0.1 / 足摩擦 0.4）での実測は go2_rl `doc/mit_pure.md`:

| 指令 | 到達 | 接触点滑り |
|---|---|---|
| vx 0.3 | 0.303（101 %） | 0.074（25 %） |
| vx 0.6 | 0.614（102 %） | 0.136（22 %） |
| vx 1.0 | 1.001（100 %） | 0.216（22 %） |
| wz 0.8（その場旋回） | 0.623（78 %） | 0.084 |
| vy 0.2 | 0.198（99 %） | 0.091 |

前任の Rival から**接触点滑りが半減**しており（速度は落ちていない）、
レッグオドメトリの系統誤差が小さい = 76 番目の入力が汚れにくい。
滑りをさらに減らした Grip3 もあるが、静止から指令 1.0 を階段状に入れると
倒れかけるので**実機・テレオペには使わない**（数字キーは一気に飛ぶ）。

go2.misa は粘性ダンピング 2.0 の**悲観**プラントなので、そこでの到達速度は
指令の 7〜8 割で、cmd 1.0 は転倒する（Python 側の同条件プラントと一致する
既知の限界。現実的な粘性 0.1 のモデルでは 1.0 → 1.04 m/s）。

診断: `GO2_SIM_TRUTH_VEL=1` で 76 入力の体速度を MuJoCo の真値に差し替え、
脚オドメトリ誤差の影響を切り分けられる（実測: 真値 0.199 に対し推定 0.064
と 3 倍ずれても歩行結果はほぼ不変）。

## GRU 契約（再帰方策）

```bash
cargo run --release -- policy \
  --model  <run>/model_49.onnx \
  --estimator <run>/estimator_42.onnx
```

go2_rl `export_gru_policy.py` が出す**2 入力 2 出力**のグラフ
（`observation[1,76]` + `hidden_in[1,1,128]` → `action[1,36]` +
`hidden_out[1,1,128]`）。Pure76 との違いは 4 つで、どれも外せない:

1. **ランタイムが状態を持つ**。前周期の `hidden_out` が次周期の `hidden_in`。
   リセット時は隠れ状態・前回行動・速度履歴を**同時に**ゼロへ戻す。
2. **観測 73:76 の速度は凍結推定器が作る** — 脚オドメトリではない。
   73 次元（基底 37 + 前回行動 36）を 6 フレーム、古い順に並べた 438 を
   `--estimator` のグラフへ通す。起動直後は現在フレームを 6 枚で埋める。
3. **指令域は vx ∈ [−0.16, 2.0] / vy ≡ 0 / wz ±0.8**（採用チェックポイントの
   `env.yaml`）。横指令は**学習していない**ので 0 に固定する（悪くなるので
   はなく、見たことのない入力になる）。
4. τ_ff は無し、既定姿勢は Pure と同じ 0.30 m のしゃがみ、デコードも同じ
   （`q = default + 0.25a`、`Kp = 45 + 12.5a`、`Kd = 2 + 0.5a`）。

`--gru-host-velocity` で推定器の代わりに脚オドメトリを使える。**契約から
外れる診断用**（別の入力分布になる。go2_rl の audit で MuJoCo 挙動が変わる
ことが測られている）。`--estimator` との併用はエラー。

契約の詳細・パリティ試験の手順・実測値は `doc/gru_deploy.md`。
