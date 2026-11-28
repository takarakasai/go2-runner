#!/usr/bin/env bash
# **建てる口を 1 つにする**（§119 E.20）。
#
#   ./scripts/build.sh sim [--gate <ONNX>]   評価・基準値・予行で走らせる版
#   ./scripts/build.sh dds [--gate <ONNX>]   実機構成（--no-default-features）
#   ./scripts/build.sh render [--gate <ONNX>]  動画を撮る版（--video-dir）
#
# # なぜこの script があるか
#
# **feature の違う 2 つのビルドが `target/release/go2-run` を取り合っていた。**
# §119 E.6 では 12 日前の実行ファイルが**見張り 3 つを丸ごと欠いたまま**走り、
# 症状は「出力の行が消える」だけだった（終了コード 0・警告なし）。
#
# 規約は**あった** —— `.gitignore` に
# 「`target-nodefault/` = 実機構成の検証ビルド。評価系が使う
# `target/release/go2-run`（sim つき）を壊さないために分けている」と書いてある。
# ところが **README と実機の手順書は `cargo build --release --no-default-features`
# を既定の target に建てろと書いていた** —— 規約が 2 箇所で矛盾し、
# **`.gitignore` の側は文書にも script にも 1 度も出てこなかった**。
# 2026-11-22 に 2 度踏んだ（§119 E.17 と E.19）。
#
# **注記は古くなっても通る。規約は口を 1 つにして初めて守られる。**
set -u
MODE="${1:-}"; shift || true
R="$(cd "$(dirname "$0")/.." && pwd)"
GATE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gate) GATE="${2:-}"; shift 2 ;;
    *) echo "知らない引数: $1" >&2; exit 2 ;;
  esac
done

# **MuJoCo の探し方は `build_sim.sh` が持っている**（置き場 3 通り +
# 自動ダウンロード）。ここで書き直すと**同じ論理が 2 本**になるので
# **委譲する** —— γ（§119 E.19）で見張りの複製を 1 箇所に寄せたのと同じ理由。
case "$MODE" in
sim)
  # 評価系が使う版。**既定の target に建てる**（go2_rl の harness が指す先）。
  OUT="$R/target"
  echo "build: sim を $OUT に建てます（scripts/build_sim.sh に委譲）"
  ( cd "$R" && "$R/scripts/build_sim.sh" ) || exit 1
  ;;
dds)
  # 実機構成。**別の target に建てる** —— sim つきの実行ファイルを壊さない。
  OUT="$R/target-nodefault"
  echo "build: dds を $OUT に建てます（cargo build --release --no-default-features）"
  ( cd "$R" && CARGO_TARGET_DIR="$OUT" cargo build --release --no-default-features ) || exit 1
  ;;
render)
  # 動画を撮る版（`--video-dir`）。**3 つめの target に建てる** ——
  # 測定に使う `target/release/go2-run` を feature の違うビルドに
  # 取り合わせない（§119 E.6 / E.17 / E.19 / E.20 で踏んだ型）。
  # **測定の実行ファイルはこれではない。** 動画は測定の再生であって
  # 測定そのものではないので、基準値はいつも sim の版で取る。
  OUT="$R/target-render"
  echo "build: render を $OUT に建てます（build_sim.sh に委譲、+render）"
  ( cd "$R" && "$R/scripts/build_sim.sh" --features render --target-dir "$OUT" ) || exit 1
  ;;
*)
  echo "使い方: $0 sim|dds|render [--gate <ONNX>]" >&2; exit 2 ;;
esac

BIN="$OUT/release/go2-run"
[ -x "$BIN" ] || { echo "build: 実行ファイルが出ていません: $BIN" >&2; exit 1; }
echo "build: **$BIN**（$(date -r "$BIN" '+%Y-%m-%d %H:%M')）"
[ -x "$OUT/release/go2-fake-robot" ] && \
  echo "build:   go2-fake-robot も同じ場所: $OUT/release/go2-fake-robot"
echo "build:   走らせる前に: GO2_RUN_BIN=$BIN $R/scripts/gate_build.sh $MODE <ONNX>"

if [ -n "$GATE" ]; then
  echo
  GO2_RUN_BIN="$BIN" "$R/scripts/gate_build.sh" "$MODE" "$GATE" || exit 1
fi
