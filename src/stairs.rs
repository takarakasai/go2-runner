//! MuJoCo の場に置く階段（静的な箱の列）。
//!
//! **なぜこの crate にあるか**: misa-plant-mujoco は `.misa` 一つから
//! シーン全体を組み立てるので、機体でないものは
//! [`SimOptions::extra_worldbody`] からしか入れられない。そこへ流す MJCF を
//! 作るのがここ。go2_rl 側の `make_go2_stairs.py` と**同じ形**の階段を出す
//! （登り、各段は上面が水平な箱、幅は y 方向、最上段の先は踏み場なし）。
//!
//! 寸法の既定は go2_rl の目標条件に合わせてある:
//! 蹴上げ 0.20 m × 10 段、踏面 0.30 m、幅 3.0 m。
//!
//! 階段を置いたら**接地摩擦も合わせること**。go2_rl の MuJoCo ハーネスは
//! `--foot-friction 0.8` で測っており、既定のままだと段鼻で滑って比較に
//! ならない。
//!
//! # 閉ループの食い違いは接地判定だった — 直した（2026-09-27）
//!
//! 同じ ONNX（go2_rl の Q3/model_19847）、20 cm × 10 段・幅 3 m、
//! **実物の脚オドメトリのまま**:
//!
//! | 接地の判定 | 接地本数 | 脚オドメトリの偏り | 結果 |
//! |---|---|---|---|
//! | 接触力の**世界系 z 成分**（従来） | 0.6〜2.0 本 | **−0.72 m/s** | 5 段で崩れ横へ 8 m 流れる |
//! | 接触力の**大きさ**（現在） | 1.96 本 | **+0.01 m/s** | **開始位置 4 通りとも 10 段完登** |
//!
//! **原因**: プラントは articara の `contact_force_per_foot` を使っており、
//! あれは `out[slot] += c.force_world[2]` と**世界系 z 成分だけ**を足す。
//! 法線が +z の平地では正しいが、**階段は蹴上げや段鼻で法線が傾き、
//! 符号違いの成分が相殺して接地を取りこぼす**。接地本数が落ちると
//! 脚オドメトリ（接地足の平均）が荒れ、観測 48 次元のうち胴体速度 3 次元が
//! 壊れて方策が分布外へ出る。
//!
//! 学習側（mit_rl `contact_leg_odometry_lin_vel_b`）も Python 参照ハーネスも
//! **力の大きさ**で判定している。
//!
//! **直した場所**: articara に `contact_force_magnitude_per_foot` を足し
//! （`contact_force_per_foot` は荷重用として意味を変えずに残した）、
//! misa-plant-mujoco の接地フラグをそちらに切り替えた。
//! go2-runner 側にあった暫定の上書きは外した（プラント側の修正だけで
//! **数値が完全に一致**することを確認済み: 接地 1.96 本、推定 +0.400 対
//! 真値 +0.389、開始位置 4 通りとも 10 段完登）。
//!
//! **潰した仮説（すべて外れ）**
//! - **衝突形状のメッシュ**: go2.misa はメッシュ 21 個を衝突に使うが、同じ
//!   リンクに go2.xml と同寸法のプリミティブも持ち外側を覆っている。
//!   外した `go2_primcol.misa` と比べて**平地も階段も数値が完全一致**。
//! - **トルク上限**: `--effort-limit 23.5` で学習側に揃えると**悪化**。
//! - **制御周期**: 方策 50 Hz・物理 500 Hz で Python と一致。
//! - **推定器の 10 Hz ローパス**: 切っても直らない（むしろ荒れる）。
//! - **解析 FK**: プラントの実物と **2 mm 以内**で一致（`GO2_TRACE_ODOM=1` で照合）。
//! - **ヤコビアン**: 恒等式 `ω×p + Jq̇ = R^T(v_foot − v_base)` が 0.003 m/s で成立。
//!
//! 診断は `GO2_TRACE_ODOM=1` で出る（FK 照合と恒等式の突き合わせ）。

/// `--stairs` の指定。
/// `蹴上げ,段数,踏面,幅,開始x,摩擦,天端の踏み場,天端の幅,向き` の順、後ろは省略可。
///
/// **8 番目と 9 番目は §119 E.28 への対処**（2026-11-23）。7 要素までの指定では
/// **MJCF が 1 byte も変わらない**（`yaw_deg = 0` のときは回転属性を書かず、
/// `top_width_m` は省略すると `width_m` に等しくなる）。
#[derive(Debug, Clone, PartialEq)]
pub struct StairsSpec {
    /// 1 段の高さ [m]。
    pub rise_m: f64,
    /// 段数。
    pub steps: usize,
    /// 踏面の奥行き [m]（進行方向）。
    pub run_m: f64,
    /// 階段の幅 [m]（横方向）。
    pub width_m: f64,
    /// 1 段目の立ち上がりの x [m]。手前に助走距離を取る。
    pub start_x_m: f64,
    /// 段の接触摩擦の滑り成分。go2_rl のハーネスの既定と同じ 0.8。
    pub friction: f64,
    /// 最上段の先に足す踏み場の奥行き [m]。0 なら足さない。
    ///
    /// **なぜ要るか**: 天端に踏み場が無いと、登りきった機体がそのまま踏み外す。
    /// 「登れたか」と「天端で踏み外したか」が混ざって判定できない
    /// （go2_rl 側も同じ理由で `make_go2_stairs.py --top-platform` を持つ）。
    pub top_platform_m: f64,
    /// 天端の踏み場の**幅** [m]（横方向）。省略すると段と同じ `width_m`。
    ///
    /// **なぜ段と別に要るか（§119 E.28、型 13 の 3 つめの軸）**: 段と天端に
    /// 同じ `hy` を使っていたので、**天端 28 m も幅 3.0 m の高い通路**だった。
    /// `--duration 30` では 14 m 歩くので、「横の端に届いた」は
    /// **「階段から外れた」ではなく「3 m 幅の通路を 14 m 歩いて横に溜まったか」**
    /// を測っていた（端に届いた 6 本のうち階段の上は 1 本だけで、3 本は 30 s の
    /// **最後の 1 秒**に鳴った）。天端だけ広くすれば、横の端の事象は
    /// **階段の上のものだけ**になる。**段の幅は変えないので段数は不変**。
    pub top_width_m: f64,
    /// 階段全体の向き [deg]。**1 段目の立ち上がりの中心 `(start_x_m, 0)` を
    /// 軸に z 回転**する。0 なら回転属性を書かない（= 既存の MJCF と同一）。
    ///
    /// **なぜ要るか（§119 E.27）**: 一定の旋回指令を受けた機体は
    /// **半径 `r = v ÷ ω` の円**を描き、円が 1 段目に届かないので 0 段になる
    /// —— **治具が円の半径を測っていて、旋回の能力を測れない**。
    /// 機体ではなく**階段を回す**と、機体は世界系 +x に真っ直ぐ歩いたまま
    /// **斜めから階段に入る**。機体の系が世界系のままなので
    /// `変位 (x,y)` も方位サーボの基準もそのまま読める。
    ///
    /// **幾何の余裕を先に確かめること**: 斜めに入ると段を横切るので、
    /// 奥行き `踏面 × 段数` を登る間に横へ `奥行き × tan(向き)` ずれる。
    /// `幅 ÷ 2` がそれを下回ると**登り切る前に横から出る** = 型 13 の再発。
    pub yaw_deg: f64,
}

impl Default for StairsSpec {
    fn default() -> Self {
        Self {
            rise_m: 0.20,
            steps: 10,
            run_m: 0.30,
            width_m: 3.0,
            start_x_m: 1.2,
            friction: 0.8,
            top_platform_m: 2.0,
            top_width_m: 3.0,
            yaw_deg: 0.0,
        }
    }
}

impl StairsSpec {
    /// `"0.20,10,0.30,3.0,1.2"` を読む。後ろの要素は省略すると既定値。
    /// 空文字は既定そのもの（`--stairs ""` ではなく `--stairs default` を想定）。
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut out = Self::default();
        if s == "default" {
            return Ok(out);
        }
        let f: Vec<&str> = s.split(',').map(|t| t.trim()).filter(|t| !t.is_empty()).collect();
        if f.is_empty() {
            return Err("--stairs の書式は 蹴上げ,段数,踏面,幅,開始x（後ろは省略可）".into());
        }
        let num = |t: &str, name: &str| -> Result<f64, String> {
            t.parse::<f64>().map_err(|_| format!("--stairs の {name} が数でありません: {t:?}"))
        };
        out.rise_m = num(f[0], "蹴上げ")?;
        if let Some(t) = f.get(1) {
            out.steps = t.parse::<usize>().map_err(|_| format!("--stairs の段数が整数でありません: {t:?}"))?;
        }
        if let Some(t) = f.get(2) { out.run_m = num(t, "踏面")?; }
        if let Some(t) = f.get(3) { out.width_m = num(t, "幅")?; }
        if let Some(t) = f.get(4) { out.start_x_m = num(t, "開始x")?; }
        if let Some(t) = f.get(5) { out.friction = num(t, "摩擦")?; }
        if let Some(t) = f.get(6) { out.top_platform_m = num(t, "天端の踏み場")?; }
        // **天端の幅は省略すると段と同じ**。7 要素までの既存の指定で
        // MJCF が変わらないための要（`Default` の 3.0 に落ちると、
        // 幅 12.0 m の指定で天端だけ 3.0 m になってしまう）。
        out.top_width_m = out.width_m;
        if let Some(t) = f.get(7) { out.top_width_m = num(t, "天端の幅")?; }
        if let Some(t) = f.get(8) { out.yaw_deg = num(t, "向き")?; }
        if out.rise_m <= 0.0 { return Err("--stairs の蹴上げは正の値".into()); }
        if out.steps == 0 { return Err("--stairs の段数は 1 以上".into()); }
        if out.run_m <= 0.0 { return Err("--stairs の踏面は正の値".into()); }
        if out.width_m <= 0.0 { return Err("--stairs の幅は正の値".into()); }
        if out.top_width_m <= 0.0 { return Err("--stairs の天端の幅は正の値".into()); }
        // 90° で段の面が進行方向と平行になり、助走路から 1 段目に届かない
        // （§119 E.27 の「治具が別のものを測る」の再発）。
        if out.yaw_deg.abs() >= 90.0 { return Err("--stairs の向きは ±90 度未満".into()); }
        Ok(self_checked(out))
    }

    /// `</worldbody>` の直前に差し込む MJCF。
    ///
    /// 各段は**地面まで届く箱**にする（薄板を浮かせると、踏み外した足が
    /// 下をすり抜けて段の内側に入り込み、接触が病的になる）。
    /// 箱は中心と半長で指定するので、n 段目（1 始まり）は
    /// 上面 z = n·rise、下面 z = 0 → 中心 z = n·rise/2、半長 z = n·rise/2。
    pub fn to_mjcf(&self) -> String {
        let hy = self.width_m * 0.5;
        // 向き 0 のときは回転属性を書かない —— 既存の 7 要素の指定で
        // MJCF が 1 byte も変わらないことが、E.24 / E.27c / E.28 の数と
        // 並べられる条件（§119 E.28.5）。
        let (c, sn) = (self.yaw_deg.to_radians().cos(), self.yaw_deg.to_radians().sin());
        let quat = if self.yaw_deg == 0.0 {
            String::new()
        } else {
            let h = 0.5 * self.yaw_deg.to_radians();
            format!(" quat=\"{:.9} 0 0 {:.9}\"", h.cos(), h.sin())
        };
        // 1 段目の立ち上がりの中心を軸に回す。
        let place = |cx: f64| -> (f64, f64) {
            if self.yaw_deg == 0.0 {
                return (cx, 0.0);
            }
            let d = cx - self.start_x_m;
            (self.start_x_m + c * d, sn * d)
        };
        let mut s = String::from("\n    <!-- go2-runner --stairs -->\n");
        for n in 1..=self.steps {
            let top = n as f64 * self.rise_m;
            let x0 = self.start_x_m + (n - 1) as f64 * self.run_m;
            // 最上段だけは踏み場を長く取らず、他と同じ踏面にする
            // （go2_rl の tgt_stairs と同じ。天端に踏み場があると
            //  「登り切った」の判定が甘くなる）。
            let hx = self.run_m * 0.5;
            let cx = x0 + hx;
            // **摩擦は明示し `priority` を付ける。** 書かないと MuJoCo は
            // 足 geom と段 geom の摩擦を混ぜるので、go2_rl の
            // `make_go2_stairs.py` が出す階段（`friction="0.8 0.02 0.01"
            // condim="6" priority="1"`）と接触が一致せず、同じ方策・同じ
            // 寸法でも結果が食い違う。**比較できることが目的**なので合わせる。
            let (px, py) = place(cx);
            s.push_str(&format!(
                "    <geom name=\"stair_{n}\" type=\"box\" pos=\"{px:.4} {py_s} {:.4}\" \
                 size=\"{hx:.4} {hy:.4} {:.4}\"{quat} rgba=\"0.45 0.45 0.5 1\" \
                 friction=\"{mu:.3} 0.02 0.01\" condim=\"6\" priority=\"1\"/>\n",
                top * 0.5,
                top * 0.5,
                py_s = fmt_y(py),
                mu = self.friction
            ));
        }
        if self.top_platform_m > 0.0 {
            let top = self.steps as f64 * self.rise_m;
            let x0 = self.start_x_m + self.steps as f64 * self.run_m;
            let hx = self.top_platform_m * 0.5;
            // **天端だけ別の幅**（§119 E.28）。段の `hy` は使わない。
            let hy_top = self.top_width_m * 0.5;
            let (px, py) = place(x0 + hx);
            s.push_str(&format!(
                "    <geom name=\"stair_top\" type=\"box\" pos=\"{px:.4} {py_s} {:.4}\" \
                 size=\"{hx:.4} {hy_top:.4} {:.4}\"{quat} rgba=\"0.45 0.45 0.5 1\" \
                 friction=\"{mu:.3} 0.02 0.01\" condim=\"6\" priority=\"1\"/>\n",
                top * 0.5,
                top * 0.5,
                py_s = fmt_y(py),
                mu = self.friction
            ));
        }
        s
    }

    /// 胴体の真下にある地形の高さ [m]。`to_mjcf` が出す箱と**同じ面**を返す。
    ///
    /// **なぜ要るか**: go2_rl の sim2sim は登坂の進捗を
    /// `max_terrain_under_base_m`（胴体真下の地形の最高高さ、姿勢が 45° 未満の
    /// 間だけ）で測っている。ランタイム側を同じ物差しで採点しないと、
    /// 「sim2sim の 423/432 がランタイムでも出るか」を比べられない。
    /// 箱は軸平行なので、面は閉じた形で書ける（MuJoCo に問い合わせない）。
    pub fn height_at(&self, x: f64, y: f64) -> f64 {
        // **世界系 → 階段の系**（`to_mjcf` の `place` の逆）。向き 0 では恒等。
        let (x, y) = if self.yaw_deg == 0.0 {
            (x, y)
        } else {
            let (c, sn) = (self.yaw_deg.to_radians().cos(), self.yaw_deg.to_radians().sin());
            let (dx, dy) = (x - self.start_x_m, y);
            (self.start_x_m + c * dx + sn * dy, -sn * dx + c * dy)
        };
        let last_edge = self.start_x_m + self.steps as f64 * self.run_m;
        // **天端は段と別の幅**（§119 E.28）。幅の判定を段と天端で分ける。
        if self.top_platform_m > 0.0
            && x >= last_edge
            && x <= last_edge + self.top_platform_m
        {
            if y.abs() > self.top_width_m * 0.5 {
                return 0.0;
            }
            return self.steps as f64 * self.rise_m;
        }
        if y.abs() > self.width_m * 0.5 {
            return 0.0;
        }
        if x < self.start_x_m || x >= last_edge {
            return 0.0;
        }
        let n = ((x - self.start_x_m) / self.run_m).floor() as usize + 1;
        n.min(self.steps) as f64 * self.rise_m
    }

    /// 斜めに入ったとき、**登り切る前に横から出ないか**の余裕 [m]。
    ///
    /// 奥行き `踏面 × 段数` を登る間に階段の系で横へ
    /// `奥行き × tan(向き)` ずれるので、`幅 ÷ 2` からそれと胴体の半幅を引く。
    /// **負なら治具が能力ではなく幅を測る**（§119 E.27 / E.28 の型 13）。
    /// 走らせる前に当てるための関数で、物理には使わない。
    ///
    /// # **これだけでは足りない**（§119 E.30 で実測した）
    ///
    /// 射程は**階段の上だけ**。走行は登り切った後も続くので、
    /// **天端を歩く間も横へずれ続ける** —— §119 E.30 では幅 12.0 m・
    /// 向き ±30° の 16 本のうち 14 本が `--tilt-abort` で中止し、
    /// **その 14 本すべてが階段の系で `\|yl\|` 5.90〜6.07 m**
    /// （天端の半幅 6.00 m）= **天端の横の端**だった（正常終了 41 本の
    /// 最大は 5.70 m で重なりが無い）。この関数は同じ面で
    /// **+4.1 m 以上**を返していた = **検査が通って治具が噛んだ**。
    ///
    /// **走行全体は [`run_margin_m`] で当てる。**
    pub fn diagonal_margin_m(&self, body_half_width_m: f64) -> f64 {
        let depth = self.run_m * self.steps as f64;
        self.width_m * 0.5 - depth * self.yaw_deg.to_radians().tan().abs() - body_half_width_m
    }

    /// 斜めに入ったとき、**走行の終わりまで**横の端に届かないかの余裕 [m]。
    ///
    /// 機体は世界系 +x に歩くので、階段の系の横位置は
    /// `\|yl\| ≈ 進んだ距離 × \|sin(向き)\|`。登り切った後は**天端**を
    /// 歩くので、引く相手は**天端の半幅**。
    ///
    /// **これが本来の射程**（[`diagonal_margin_m`] は階段の上だけ）。
    /// §119 E.30 の面（幅・天端 12.0 m、`vx 0.6` × `duration 30` = 18 m）では
    /// 10° +2.72 / **20° −0.31** / **30° −3.15** m —— **±20° で既に負**で、
    /// 実測の中止は 30° で起きた（18 m まで歩かず 13 m 前後で端に届いた）。
    ///
    /// **治具の余裕は、測りたい地物の長さではなく走行の長さで取る。**
    pub fn run_margin_m(&self, travel_m: f64, body_half_width_m: f64) -> f64 {
        self.top_width_m * 0.5
            - travel_m * self.yaw_deg.to_radians().sin().abs()
            - body_half_width_m
    }
}

/// `pos` の y 成分。**向き 0 では `0` と書く**（従来と 1 byte も変えないため。
/// `{:.4}` では `0.0000` になって文字列が変わる）。
fn fmt_y(y: f64) -> String {
    if y == 0.0 {
        "0".into()
    } else {
        format!("{y:.4}")
    }
}

fn self_checked(s: StairsSpec) -> StairsSpec {
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 天端の踏み場は最上段と同じ高さで、階段の先に付く。
    #[test]
    fn top_platform_sits_level_with_the_last_step() {
        let s = StairsSpec { rise_m: 0.2, steps: 2, run_m: 0.3, width_m: 1.0,
                             start_x_m: 0.0, friction: 0.8, top_platform_m: 1.0,
                             top_width_m: 1.0, yaw_deg: 0.0 };
        let x = s.to_mjcf();
        // 最上段の上面 0.4 -> 中心 z 0.2、半長 z 0.2。x は 0.6 から 1.0 m ぶん。
        assert!(x.contains("stair_top"), "{x}");
        assert!(x.contains("pos=\"1.1000 0 0.2000\""), "{x}");
        assert!(x.contains("size=\"0.5000 0.5000 0.2000\""), "{x}");
    }

    #[test]
    fn parse_defaults_and_overrides() {
        assert_eq!(StairsSpec::parse("default").unwrap(), StairsSpec::default());
        let s = StairsSpec::parse("0.15,5").unwrap();
        assert_eq!(s.rise_m, 0.15);
        assert_eq!(s.steps, 5);
        // 省略した分は既定のまま
        assert_eq!(s.run_m, StairsSpec::default().run_m);
        let s = StairsSpec::parse("0.2,10,0.3,3.0,1.5").unwrap();
        assert_eq!(s.start_x_m, 1.5);
    }

    #[test]
    fn parse_rejects_nonsense() {
        assert!(StairsSpec::parse("").is_err());
        assert!(StairsSpec::parse("abc").is_err());
        assert!(StairsSpec::parse("0.0,3").is_err());
        assert!(StairsSpec::parse("0.2,0").is_err());
    }

    /// **各段の上面が n·rise で、箱が地面まで届いている**ことを確かめる。
    /// ここを間違えると段が浮き、踏み外した足が下へ潜る。
    #[test]
    fn boxes_reach_the_ground_and_top_out_at_n_rise() {
        let s = StairsSpec { friction: 0.8, top_platform_m: 0.0, rise_m: 0.2, steps: 3, run_m: 0.3, width_m: 3.0, start_x_m: 1.0,
                             top_width_m: 3.0, yaw_deg: 0.0 };
        let x = s.to_mjcf();
        // 3 段目: 上面 0.6 → 中心 z 0.3、半長 z 0.3
        assert!(x.contains("stair_3"), "{x}");
        assert!(x.contains("0.3000\" size=\"0.1500 1.5000 0.3000\""), "{x}");
        // 1 段目の x: start 1.0 + 半長 0.15 = 1.15
        assert!(x.contains("pos=\"1.1500 0 0.1000\""), "{x}");
    }

    /// `height_at` は `to_mjcf` が出す階段と同じ面を返す。
    /// go2_rl の `tgt_stairs_200_s120.xml`（蹴上げ 0.20 × 10 段、踏面 0.30、
    /// 開始 x 1.2、天端 1.2+3.0=4.2 から）と同じ値であることを確かめる。
    #[test]
    fn height_at_matches_the_staircase_surface() {
        let s = StairsSpec { rise_m: 0.2, steps: 10, run_m: 0.3, width_m: 3.0,
                             start_x_m: 1.2, friction: 0.8, top_platform_m: 1.0,
                             top_width_m: 3.0, yaw_deg: 0.0 };
        assert_eq!(s.height_at(0.0, 0.0), 0.0);       // 助走路
        assert_eq!(s.height_at(1.19, 0.0), 0.0);      // 1 段目の直前
        assert!((s.height_at(1.21, 0.0) - 0.2).abs() < 1e-12);   // 1 段目
        assert!((s.height_at(1.49, 0.0) - 0.2).abs() < 1e-12);
        assert!((s.height_at(1.51, 0.0) - 0.4).abs() < 1e-12);   // 2 段目
        assert!((s.height_at(4.19, 0.0) - 2.0).abs() < 1e-12);   // 10 段目
        assert!((s.height_at(4.50, 0.0) - 2.0).abs() < 1e-12);   // 天端の踏み場
        assert_eq!(s.height_at(5.30, 0.0), 0.0);      // 踏み場の先は何も無い
        assert_eq!(s.height_at(2.0, 1.6), 0.0);       // 幅の外
    }

    /// 天端の踏み場が無い指定では、最上段の先はすぐ 0 に落ちる。
    #[test]
    fn height_at_without_a_top_platform_drops_off() {
        let s = StairsSpec { rise_m: 0.2, steps: 2, run_m: 0.3, width_m: 1.0,
                             start_x_m: 0.0, friction: 0.8, top_platform_m: 0.0,
                             top_width_m: 1.0, yaw_deg: 0.0 };
        assert!((s.height_at(0.5, 0.0) - 0.4).abs() < 1e-12);
        assert_eq!(s.height_at(0.61, 0.0), 0.0);
    }

    /// 段は x 方向に踏面ぶんずつ前へ出る。
    #[test]
    fn steps_advance_by_one_run_each() {
        let s = StairsSpec { friction: 0.8, top_platform_m: 0.0, rise_m: 0.2, steps: 2, run_m: 0.3, width_m: 1.0, start_x_m: 0.0,
                             top_width_m: 1.0, yaw_deg: 0.0 };
        let x = s.to_mjcf();
        assert!(x.contains("pos=\"0.1500 0 0.1000\""), "{x}");
        assert!(x.contains("pos=\"0.4500 0 0.2000\""), "{x}");
    }
    /// **7 要素までの指定で MJCF が 1 byte も変わらない。**
    /// これが E.24 / E.27c / E.28 の数と並べられる条件（§119 E.28.5）。
    /// 幅 12.0 m を指定したとき、**天端も 12.0 m になる**（`Default` の 3.0 に
    /// 落ちない）—— ここを間違えると「天端だけ細い」治具が黙って出る。
    #[test]
    fn seven_fields_keep_the_old_mjcf_byte_for_byte() {
        // E.28 の走行器が渡している文字列そのもの。
        let s = StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0").unwrap();
        assert_eq!(s.top_width_m, 3.0);
        assert_eq!(s.yaw_deg, 0.0);
        let x = s.to_mjcf();
        assert!(!x.contains("quat"), "向き 0 で回転属性が出た: {x}");
        // y は `0`（`0.0000` ではない）
        assert!(x.contains("pos=\"1.4000 0 0.1000\""), "{x}");
        assert!(x.contains("size=\"0.1500 1.5000 0.1000\""), "{x}");
        // 天端: 1.25 + 3.0 = 4.25 から 28 m → 中心 18.25、半長 14.0、hy 1.5
        assert!(x.contains("pos=\"18.2500 0 1.0000\" size=\"14.0000 1.5000 1.0000\""), "{x}");

        // E.27c の幅 12.0 m の指定（7 要素）でも天端は段と同じ 12.0 m
        let w = StairsSpec::parse("0.20,10,0.30,12.0,1.20,0.8,28.0").unwrap();
        assert_eq!(w.top_width_m, 12.0);
        assert!(w.to_mjcf().contains("size=\"14.0000 6.0000 1.0000\""), "{}", w.to_mjcf());
    }

    /// **天端だけ広くする**（§119 E.28、型 13 の 3 つめの軸）。
    /// 段の `hy` は動かない = **段数は不変**。
    #[test]
    fn the_top_platform_can_be_wider_than_the_steps() {
        let s = StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0,12.0").unwrap();
        let x = s.to_mjcf();
        // 段は 1.5（変わらない）
        assert!(x.contains("pos=\"1.4000 0 0.1000\""), "{x}");
        assert!(x.contains("size=\"0.1500 1.5000 0.1000\""), "段の幅が動いた: {x}");
        // 天端だけ 6.0
        assert!(x.contains("size=\"14.0000 6.0000 1.0000\""), "{x}");
        // 面の判定も分かれる: 階段の上の y 2.0 m は空、天端の y 2.0 m は天端
        assert_eq!(s.height_at(2.0, 2.0), 0.0);
        assert!((s.height_at(10.0, 2.0) - 2.0).abs() < 1e-12);
        // 天端でも 6.0 m の外は空
        assert_eq!(s.height_at(10.0, 6.1), 0.0);
    }

    /// **階段を回す**（§119 E.27 への対処）。1 段目の立ち上がりの中心は
    /// 動かず、奥の段が横へ出る。`height_at` は同じ面を返す。
    #[test]
    fn yaw_rotates_the_whole_staircase_about_the_first_riser() {
        let s = StairsSpec::parse("0.20,10,0.30,12.0,1.20,0.8,28.0,12.0,30").unwrap();
        let x = s.to_mjcf();
        assert!(x.contains("quat="), "{x}");
        // 1 段目の中心は 1.20 から 0.15 奥 → 回すと (1.20+0.15cos30, 0.15sin30)
        let (c, sn) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let want = format!("pos=\"{:.4} {:.4} 0.1000\"", 1.20 + 0.15 * c, 0.15 * sn);
        assert!(x.contains(&want), "{want} が無い: {x}");

        // 面: 1 段目の立ち上がりの直後（階段の系で x=1.25）は 0.2 m。
        // 世界系へ回して問い合わせても同じ値が返る。
        let (lx, ly) = (1.25f64, 0.0f64);
        let (wx, wy) = (1.20 + c * (lx - 1.20) + 0.0, sn * (lx - 1.20) + c * ly);
        assert!((s.height_at(wx, wy) - 0.2).abs() < 1e-12, "{} at ({wx},{wy})", s.height_at(wx, wy));
        // 階段の系で助走路側は 0
        let (wx, wy) = (1.20 - 0.1 * c, -0.1 * sn);
        assert_eq!(s.height_at(wx, wy), 0.0);
        // 回転の中心そのものは 1 段目（境界は x >= start_x 側）
        assert!((s.height_at(1.20, 0.0) - 0.2).abs() < 1e-12);
    }

    /// **幾何の余裕**: 斜めに入ると段を横切るので、幅が足りないと
    /// 登り切る前に横から出る（型 13 の再発）。走らせる前に当てる。
    #[test]
    fn diagonal_margin_says_when_the_fixture_measures_width_again() {
        // 幅 3.0 m・奥行き 3.0 m・胴体の半幅 0.15 m
        let narrow = StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0,12.0,20").unwrap();
        // 1.5 - 3.0*tan20 - 0.15 = 1.5 - 1.092 - 0.15 = +0.258
        assert!((narrow.diagonal_margin_m(0.15) - 0.258).abs() < 0.01,
                "{}", narrow.diagonal_margin_m(0.15));
        // 30° では負 = 幅を測ってしまう
        let narrow30 = StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0,12.0,30").unwrap();
        assert!(narrow30.diagonal_margin_m(0.15) < 0.0,
                "{}", narrow30.diagonal_margin_m(0.15));
        // 幅 12.0 m なら 30° でも余裕がある
        let wide = StairsSpec::parse("0.20,10,0.30,12.0,1.25,0.8,28.0,12.0,30").unwrap();
        assert!(wide.diagonal_margin_m(0.15) > 3.0, "{}", wide.diagonal_margin_m(0.15));
        // 向き 0 では幅の半分から胴体を引くだけ
        let flat = StairsSpec::parse("0.20,10,0.30,3.0,1.25").unwrap();
        assert!((flat.diagonal_margin_m(0.15) - 1.35).abs() < 1e-9);
    }

    /// **走行全体の余裕**（§119 E.30 で実測した射程の取り違え）。
    /// `diagonal_margin_m` が正を返す面で `run_margin_m` が負になることを
    /// **同じ面で**押さえる —— これが「検査が通って治具が噛んだ」の形。
    #[test]
    fn the_run_margin_catches_what_the_climb_margin_misses() {
        // §119 E.30 の面: 幅 12.0 m・天端 12.0 m・`vx 0.6` × `duration 30` = 18 m
        let travel = 18.0;
        for (yaw, want_run) in [(10.0, 2.724), (20.0, -0.306), (30.0, -3.150)] {
            let s = StairsSpec::parse(&format!("0.20,10,0.30,12.0,1.30,0.8,28.0,12.0,{yaw}"))
                .unwrap();
            // 階段の上の余裕は 3 水準すべて**正**（これが見落としの正体）
            assert!(s.diagonal_margin_m(0.15) > 4.0,
                    "向き {yaw}: 階段の余裕 {}", s.diagonal_margin_m(0.15));
            let got = s.run_margin_m(travel, 0.15);
            assert!((got - want_run).abs() < 0.01, "向き {yaw}: 走行の余裕 {got}");
        }
        // 向き 0 では走行の長さに依らない
        let flat = StairsSpec::parse("0.20,10,0.30,12.0,1.30,0.8,28.0,12.0,0").unwrap();
        assert!((flat.run_margin_m(100.0, 0.15) - 5.85).abs() < 1e-9);
        // 天端が狭いと走行の余裕はさらに縮む（引く相手は天端の半幅）
        let narrow_top = StairsSpec::parse("0.20,10,0.30,12.0,1.30,0.8,28.0,3.0,10").unwrap();
        assert!(narrow_top.run_margin_m(18.0, 0.15) < 0.0,
                "{}", narrow_top.run_margin_m(18.0, 0.15));
    }

    /// 向きの指定は ±90° 未満（90° で段の面が進行方向と平行になる）。
    #[test]
    fn parse_rejects_a_useless_yaw() {
        assert!(StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0,3.0,90").is_err());
        assert!(StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0,3.0,-90").is_err());
        assert!(StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0,0.0").is_err());
        assert!(StairsSpec::parse("0.20,10,0.30,3.0,1.25,0.8,28.0,3.0,89.9").is_ok());
    }

}
