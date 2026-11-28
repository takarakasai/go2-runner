#!/usr/bin/env bash
# 門 7 ——「走らせる実行ファイルが、要る能力を持っているか」を当てる。
#
#   ./scripts/gate_build.sh dds <ONNX>   実機で走らせる前（手順 1〜9）
#   ./scripts/gate_build.sh sim <ONNX>   sim で基準値を取る前
#   ./scripts/gate_build.sh render <ONNX> 動画を撮る前（--video-dir が在るか）
#
# **なぜ「旗を知っているか」では足りないか**（2026-11-21、§119 E.10）:
# 旗の検査（`--track-win-s` を知っているか）は**版の新しさ**しか測らない。
# `sim` は既定の feature ではない（`default = ["viz"]`）ので、11/16 のビルドが
# **sim を丸ごと欠いたまま「現行」と判定された**。1 時間空振りした。
# **門は「新しいか」ではなく「できるか」を聞く。**
#
# **本物の ONNX を渡すこと。** 存在しないパスでは ONNX の読み込みが先に落ちて
# 能力の検査に届かない（同日に踏んだ。§119 E.5 の「成立しない検査」）。
# `nm -D | grep mujoco` も使えない —— mujoco は実行時に動的に読むので
# **sim 有り・無しのどちらでも 0** と出る。
set -u
MODE="${1:-}"; MODEL="${2:-}"
R="$(cd "$(dirname "$0")/.." && pwd)"
MISA="$R/models/unitree_go2/go2.misa"
[ -z "$MODE" ] && { echo "使い方: $0 dds|sim <ONNX>" >&2; exit 2; }
# **実行ファイルは mode ごとに決める**（§119 E.20）。sim と実機構成が 1 つの
# パスを取り合っていたので、**門が相手の版を当ててしまう**ことがあった。
# `scripts/build.sh` が建てる先と同じ対応にしてある。
case "$MODE" in
  sim) DEF="$R/target/release/go2-run" ;;
  dds) DEF="$R/target-nodefault/release/go2-run" ;;
  render) DEF="$R/target-render/release/go2-run" ;;
  *) echo "門 7: mode は dds か sim か render" >&2; exit 2 ;;
esac
BIN="${GO2_RUN_BIN:-$DEF}"
[ -x "$BIN" ] || { echo "門 7: 実行ファイルがありません: $BIN
       建てる: $R/scripts/build.sh $MODE --gate <ONNX>" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "門 7: ONNX がありません（**本物を渡すこと**）: $MODEL" >&2; exit 2; }

if [ -z "${MUJOCO_DYNAMIC_LINK_DIR:-}" ]; then
  for d in "${MUJOCO_HOME:-}/lib" "$HOME/.mujoco/mujoco-3.8.0/lib"; do
    [ -e "$d/libmujoco.so.3.8.0" ] && { MUJOCO_DYNAMIC_LINK_DIR="$d"; break; }
  done
fi
export MUJOCO_DYNAMIC_LINK_DIR="${MUJOCO_DYNAMIC_LINK_DIR:-}"
# **実行ファイルと同じ target** から拾う（`target` と `target-nodefault` の 2 つある）
DDS="$(ls -d "$(dirname "$BIN")"/build/cyclonedds-sys-*/out 2>/dev/null | tail -1)"
export LD_LIBRARY_PATH="${MUJOCO_DYNAMIC_LINK_DIR}${DDS:+:$DDS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

fail() { echo "門 7: **駄目** — $1" >&2; exit 1; }
echo "門 7: $BIN （$(date -r "$BIN" '+%Y-%m-%d %H:%M')）を $MODE で当てます"

# (0) **走らせる物が、作った物か**（§119 E.6 の根）。
# 旧い門は「旗を知っているか」と「能力があるか」を聞いていたが、
# **「いま の src から建てたか」を聞いていなかった** —— 12 日前の実行ファイルは
# 旗も能力も持っている。source より古ければ落とす。
NEWER="$(find "$R/src" "$R/Cargo.toml" -newer "$BIN" 2>/dev/null | head -3)"
[ -n "$NEWER" ] && fail "実行ファイルが source より古い（建て直す: $R/scripts/build.sh $MODE）:
$(echo "$NEWER" | sed 's|^|       |')"
echo "  (0) 作った物か: src と Cargo.toml より新しい"

# (1) 版の新しさ —— 旗を知っているか。**これだけでは足りない**（上の注記）
"$BIN" policy --track-win-s 1 --model /nonexistent.onnx 2>&1 \
  | grep -q "知らないオプション" && fail "--track-win-s を知らない = 古いビルド"
echo "  (1) 旗: --track-win-s を知っている"

case "$MODE" in
sim)
  # (2) sim の能力 —— **本物の ONNX で 1 s 走らせる**
  OUT=$(timeout 120 "$BIN" policy --sim --no-keyboard --no-release \
        --model "$MODEL" --misa "$MISA" --hold --duration 1 2>&1)
  RC=$?
  echo "$OUT" | grep -q "sim が入っていません" \
    && fail "sim の feature が無い（cargo build --release --features sim）"
  [ "$RC" -eq 0 ] || fail "sim が rc=$RC で落ちた:
$(echo "$OUT" | grep -iE 'エラー|error' | head -3)"
  echo "$OUT" | grep -q "policy-sim:" || fail "policy-sim の出力が無い"
  echo "  (2) sim: 1 s 走って rc=0"
  # (3) sim の経路に見張りが**入っていること**を当てる（§119 E.15）。
  #
  # **旧い (3) は注記だった** —— 「sim の経路には見張りが無い。--tilt-abort は
  # 黙って無視される」と echo していたが、`--tilt-abort` は 2026-11-21（§119
  # E.11b）に、接地と追従は 2026-11-22（§119 E.15）に sim へ入った。
  # **門の中の注記が古くなっても門は通る** —— だから注記ではなく検査にする。
  for pat in "tilt max" "接地の見張り" "追従の見張り"; do
    echo "$OUT" | grep -q "$pat" || fail "sim の出力に「$pat」が無い = 見張りを欠いた sim ビルド"
  done
  echo "  (3) sim の見張り: 傾き・接地・追従の 3 つが出力に出る"
  ;;
dds)
  # (2) DDS の能力 —— check が機体の線の設定まで到達するか
  OUT=$("$BIN" --robot "$R/robots/go2.toml" check 2>&1)
  echo "$OUT" | grep -q "rt/lowcmd" || fail "check が rt/lowcmd を出さない = DDS の経路が無い"
  echo "  (2) DDS: check が rt/lowcmd / rt/lowstate を出す"
  # (3) 見張り 3 つが**入っていること**（§119 E.6 — 無いまま走った前例がある）
  for f in --state-stale-abort-ms --no-contact-warn-ms --track-win-s; do
    "$BIN" policy "$f" 1 --model /nonexistent.onnx 2>&1 \
      | grep -q "知らないオプション" && fail "$f を知らない = 見張りを欠いたビルド"
  done
  echo "  (3) 見張り: 古さ・接地・追従の 3 つを知っている"
  ;;
render)
  # (2) 録画の能力 —— **撮れることを、撮って当てる**。
  # 旗を知っているかでは足りない: `--video-dir` は sim だけのビルドでも
  # **解析はできる**（落ちるのは実行時）。だから 1 s 走らせて
  # **PNG が出た枚数**を数える（§119 E.5: 検査は「成立するか」を測る）。
  D="$(mktemp -d)"
  OUT=$(timeout 180 "$BIN" policy --sim --no-keyboard --no-release \
        --model "$MODEL" --misa "$MISA" --hold --duration 1 \
        --video-dir "$D" --video-fps 10 --video-size 320x240 2>&1)
  RC=$?
  echo "$OUT" | grep -q "render feature が要ります" \
    && fail "render の feature が無い（$R/scripts/build.sh render）"
  [ "$RC" -eq 0 ] || fail "録画つきの sim が rc=$RC で落ちた:
$(echo "$OUT" | grep -iE 'エラー|error|EGL' | head -3)"
  N=$(ls "$D"/frame_*.png 2>/dev/null | wc -l)
  D2X="$D"
  [ "$N" -ge 5 ] || fail "1 s・10 fps で PNG が $N 枚（5 枚未満）= 描画が出ていない"
  echo "  (2) 録画: 1 s・10 fps で PNG $N 枚、rc=0"
  # (2b) **枚数は絵の中身を何も言っていない**（2026-11-28）。1280x720 を
  # 頼んだとき、描かれたのは左上の 640x480 だけで残りは初期化されていない
  # まま PNG になり、**この門は「10 枚・rc=0」で通した**。
  # 大きさは `--video-size` が弾くようにしたので、ここでは**頼んだ大きさで
  # 出ているか**だけを当てる。**絵に機体が写っているかは機械で当てない** ——
  # 当てられない検査を「当てた」と書かない（§119 E.5）。
  F1=$(ls "$D2X"/frame_*.png 2>/dev/null | head -1)
  WH=$(ffprobe -v error -show_entries stream=width,height -of csv=p=0 "$F1" 2>/dev/null)
  [ "$WH" = "320,240" ] || fail "頼んだ 320x240 で出ていない（実測 ${WH:-読めない}）"
  echo "  (2b) 大きさ: 頼んだ 320x240 で出ている（**絵の中身は目で見ること**）"
  # (3) **鳴るべきでない例**: 測定に使う sim の版は --video-dir を
  # **黙って飛ばさずに落ちる**（§119 E.6 の「無いことは気づきにくい」）。
  SIMBIN="$R/target/release/go2-run"
  if [ -x "$SIMBIN" ] && [ "$SIMBIN" != "$BIN" ]; then
    D2="$(mktemp -d)"
    MSG=$("$SIMBIN" policy --sim --no-keyboard --no-release \
          --model "$MODEL" --misa "$MISA" --hold --duration 1 \
          --video-dir "$D2" 2>&1)
    rm -rf "$D2"
    echo "$MSG" | grep -q "render feature が要ります" \
      || fail "sim の版が --video-dir を**黙って受け入れた**（無い側で鳴っていない）"
    echo "  (3) 鳴るべきでない例: sim の版は --video-dir で落ちる"
  else
    echo "  (3) 鳴るべきでない例: sim の版が無いので飛ばした"
  fi
  rm -rf "$D"
  ;;
*) echo "門 7: mode は dds か sim か render" >&2; exit 2 ;;
esac
echo "門 7: **通った**"
