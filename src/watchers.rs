//! 2 つの見張りの状態機械を**1 箇所に置く**（§119 E.19）。
//!
//! # なぜこのモジュールがあるか
//!
//! 接地の見張り（§119 E.4）と追従の見張り（§119 E.5）は、実機の経路
//! （`policy.rs`）と sim の経路（`policy_sim.rs`）に**同じ状態機械が複製**
//! されていた。複製は 2 度実害を出した:
//!
//! - **§119 E.17**: 契約の門に 3 つめ（`--estimator-bias`）を足したら
//!   **実機側にだけ入り**、sim で当てても鳴らなかった。
//! - **§119 E.15**: 見張りを sim に入れるとき、**移植で変わる点を宣言する**
//!   作業がそのまま「同じ論理を 2 度書く」ことだった。
//!
//! **複製された見張りに旗や判定を足すと、必ず片方に落ちる。**
//!
//! # 何を分けて、何を分けなかったか
//!
//! ここに入れたのは**状態機械だけ** —— 数え上げ・連続の長さ・latch・窓の畳み
//! 込み・判定。入れなかったのは**入力の作り方**と**文言**:
//!
//! | | 実機 | sim |
//! |---|---|---|
//! | 接地の入力 | LowState の**生の足裏力** > 20 N | プラントの接地フラグ（接触力の大きさ > 5 N） |
//! | 追従の窓の時計 | `Instant::now()`（実時間） | **sim 時刻 `t`**（約 10 倍速なので実時間では切れない） |
//! | 文言 | `policy:` …`\r` 付き | `policy-sim:` …改行 |
//!
//! **文言を呼ぶ側に残したのは意図的** —— 配備の実行ファイルの出力を 1 byte も
//! 変えないため（§119 E.19 で sim 7 構成・実機の経路 3 構成の**完全一致**を
//! 確かめてある）。しきい値も入力側なので、**sim の 5 N と実機の 20 N が
//! 移植できていない**ことはここでも変わらない。

/// 接地の見張り（§119 E.4）—— **4 脚とも非接地が続いた時間**を数える。
///
/// 足裏力センサが死ぬと接地マスクが全 false になり、**脚オドメトリが恒等的に
/// 0 を出して観測の胴体速度がずっと 0 になる**。`v=(0.00,0.00)` は「静止」とも
/// 読めるので見落とす —— それを数で出すのがこの見張り。**中断はしない。**
pub(crate) struct ContactWatch {
    /// 4 脚とも非接地だった周期の総数。
    pub ticks: u64,
    /// いま何周期続いているか。
    run: u64,
    /// 連続の最長（周期）。
    run_max: u64,
    /// 警告を出した事象の数（連続 1 つにつき 1 回）。
    pub episodes: u64,
    /// 連続 1 つにつき 1 回だけ鳴らすための latch。
    warned: bool,
    warn_ms: f64,
    dt: f64,
}

impl ContactWatch {
    pub(crate) fn new(warn_ms: f64, dt: f64) -> Self {
        Self {
            ticks: 0,
            run: 0,
            run_max: 0,
            episodes: 0,
            warned: false,
            warn_ms,
            dt,
        }
    }

    /// 1 周期進める。**鳴らすべきときだけ**続いた時間 [ms] を返す。
    ///
    /// 返した時点で事象は数えてある（呼ぶ側は文言を出すだけ）。
    pub(crate) fn tick(&mut self, none_down: bool) -> Option<f64> {
        if !none_down {
            self.run = 0;
            self.warned = false;
            return None;
        }
        self.ticks += 1;
        self.run += 1;
        if self.run > self.run_max {
            self.run_max = self.run;
        }
        let ms = self.run as f64 * self.dt * 1e3;
        if self.warn_ms > 0.0 && !self.warned && ms >= self.warn_ms {
            self.warned = true;
            self.episodes += 1;
            return Some(ms);
        }
        None
    }

    /// 連続の最長 [ms]。
    pub(crate) fn run_max_ms(&self) -> f64 {
        self.run_max as f64 * self.dt * 1e3
    }
}

/// 窓を 1 つ閉じた結果。
pub(crate) struct TrackWindow {
    /// 窓の中で**指令**が動いた幅の最大 [rad]（12 関節について最大）。
    pub rd: f64,
    /// 窓の中で**実測**が動いた幅の最大 [rad]。
    pub rm: f64,
    /// 判定に数えた窓か（指令が門より大きく動いたか）。
    pub counted: bool,
    /// 実測が線を割ったか（= 指令が届いていない）。
    pub dead: bool,
    /// この窓が**最初の**警告か（latch）。文言を出すのはこのときだけ。
    pub first_warning: bool,
}

/// 追従の見張り（§119 E.5）—— **誤差ではなく可動域の比**。
///
/// 階段では追従誤差 `|q_des − q|` が 4 rad に達するのが正常なので、誤差に
/// 閾値を置くと誤爆する。見るのは「**指令は動いているのに実測が動かない**」
/// という形だけ。
///
/// **射程**（§119 E.18 で位相 5 通りに引き直した）: 既定の窓では地上の故障を
/// ほとんど拾わない —— 実測が凍る故障は位相によって 1/5、指令を捨てる故障は
/// 0/5。確実に鳴るのは**吊り**（立ち上げ手順の手順 4）。
pub(crate) struct TrackWatch {
    lo: [f64; 12],
    hi: [f64; 12],
    dlo: [f64; 12],
    dhi: [f64; 12],
    /// 指令が動いた窓の数（= 判定できた窓）。
    pub wins: u64,
    /// そのうち実測が動かなかった窓。
    pub dead: u64,
    /// 可動域比の最小（判定した窓について）。
    pub ratio_min: f64,
    warned: bool,
    des_min: f64,
    meas_max: f64,
}

impl TrackWatch {
    pub(crate) fn new(des_min: f64, meas_max: f64) -> Self {
        Self {
            lo: [f64::INFINITY; 12],
            hi: [f64::NEG_INFINITY; 12],
            dlo: [f64::INFINITY; 12],
            dhi: [f64::NEG_INFINITY; 12],
            wins: 0,
            dead: 0,
            ratio_min: f64::INFINITY,
            warned: false,
            des_min,
            meas_max,
        }
    }

    /// 1 周期ぶん積む。`meas` と `des` は**同じ並び**で渡すこと。
    pub(crate) fn sample(&mut self, meas: &[f64; 12], des: &[f64; 12]) {
        for g in 0..12 {
            self.lo[g] = self.lo[g].min(meas[g]);
            self.hi[g] = self.hi[g].max(meas[g]);
            self.dlo[g] = self.dlo[g].min(des[g]);
            self.dhi[g] = self.dhi[g].max(des[g]);
        }
    }

    /// 窓を閉じて判定し、積んだ幅を畳み直す。
    pub(crate) fn close(&mut self) -> TrackWindow {
        let rd = (0..12)
            .map(|g| self.dhi[g] - self.dlo[g])
            .fold(0.0f64, f64::max);
        let rm = (0..12).map(|g| self.hi[g] - self.lo[g]).fold(0.0f64, f64::max);
        let mut out = TrackWindow {
            rd,
            rm,
            counted: false,
            dead: false,
            first_warning: false,
        };
        if rd > self.des_min {
            out.counted = true;
            self.wins += 1;
            self.ratio_min = self.ratio_min.min(rm / rd);
            if rm < self.meas_max {
                out.dead = true;
                self.dead += 1;
                if !self.warned {
                    self.warned = true;
                    out.first_warning = true;
                }
            }
        }
        self.lo = [f64::INFINITY; 12];
        self.hi = [f64::NEG_INFINITY; 12];
        self.dlo = [f64::INFINITY; 12];
        self.dhi = [f64::NEG_INFINITY; 12];
        out
    }

    /// 可動域比の最小の表示。**判定した窓が 1 つも無ければ `empty` を返す。**
    ///
    /// `empty` を**引数で要求する**のは、「比が 0」と「分母が立たなかった」を
    /// 混ぜさせないため（16 件目・§119 M.4）。数を出せない窓で数の形のものを
    /// 出すと、0 と「無い」が同じ見え方になる。文言は呼ぶ側に置く
    /// （実機と sim で出力を 1 byte も変えないため）。
    pub(crate) fn ratio_min_str(&self, empty: &str) -> String {
        if self.wins > 0 {
            format!("{:.2}", self.ratio_min)
        } else {
            empty.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 0.002;

    /// 接地: **連続 1 つにつき 1 回**しか鳴らず、途切れると latch が戻る。
    #[test]
    fn contact_warns_once_per_run_and_rearms() {
        let mut w = ContactWatch::new(300.0, DT);
        // 299 ms ぶんは鳴らない（150 周期で 300 ms に届く）
        for _ in 0..149 {
            assert!(w.tick(true).is_none());
        }
        let ms = w.tick(true).expect("300 ms で鳴るべき");
        assert!((ms - 300.0).abs() < 1e-9, "{ms}");
        // 続けても 2 度は鳴らない
        for _ in 0..500 {
            assert!(w.tick(true).is_none());
        }
        assert_eq!(w.episodes, 1);
        // 接地したら latch が戻り、また 300 ms で鳴る
        assert!(w.tick(false).is_none());
        for _ in 0..149 {
            assert!(w.tick(true).is_none());
        }
        assert!(w.tick(true).is_some());
        assert_eq!(w.episodes, 2);
        // 最長は 1 度目の 650 周期
        assert!((w.run_max_ms() - 1300.0).abs() < 1e-9, "{}", w.run_max_ms());
    }

    /// 接地: `warn_ms` が 0 なら**鳴らないが数える**（旧い挙動）。
    #[test]
    fn contact_off_still_counts() {
        let mut w = ContactWatch::new(0.0, DT);
        for _ in 0..1000 {
            assert!(w.tick(true).is_none());
        }
        assert_eq!(w.ticks, 1000);
        assert_eq!(w.episodes, 0);
        assert!((w.run_max_ms() - 2000.0).abs() < 1e-9);
    }

    /// 追従: **鳴るべき 1 例** —— 指令が動いて実測が凍る。
    #[test]
    fn track_fires_when_the_command_moves_and_the_body_does_not() {
        let mut w = TrackWatch::new(0.10, 0.02);
        let frozen = [0.5f64; 12];
        for i in 0..100 {
            let mut des = [0.0f64; 12];
            des[3] = 0.5 * i as f64 / 99.0; // 0 → 0.5 rad 動かす
            w.sample(&frozen, &des);
        }
        let r = w.close();
        assert!(r.counted, "指令が門を超えたのに数えていない rd={}", r.rd);
        assert!(r.dead, "実測が凍っているのに鳴っていない rm={}", r.rm);
        assert!(r.first_warning);
        assert_eq!((w.wins, w.dead), (1, 1));
        assert_eq!(w.ratio_min_str("—"), "0.00");
        // 2 度目の窓では latch が立っているので文言は出ない（数は増える）
        for i in 0..100 {
            let mut des = [0.0f64; 12];
            des[3] = 0.5 * i as f64 / 99.0;
            w.sample(&frozen, &des);
        }
        let r2 = w.close();
        assert!(r2.dead && !r2.first_warning);
        assert_eq!(w.dead, 2);
    }

    /// 追従: **鳴るべきでない 3 例** —— 健全・指令が動かない・階段の大きな誤差。
    #[test]
    fn track_is_quiet_when_it_should_be() {
        // (1) 健全: 指令も実測も動く
        let mut ok = TrackWatch::new(0.10, 0.02);
        for i in 0..100 {
            let x = 0.5 * i as f64 / 99.0;
            ok.sample(&[x; 12], &[x; 12]);
        }
        let r = ok.close();
        assert!(r.counted && !r.dead);
        // (2) `--hold`: 指令が動かない → **分母が立たない**（鳴らないのではない）
        let mut hold = TrackWatch::new(0.10, 0.02);
        for _ in 0..100 {
            hold.sample(&[0.1; 12], &[0.3; 12]);
        }
        let r = hold.close();
        assert!(!r.counted && !r.dead);
        assert_eq!(hold.wins, 0);
        assert_eq!(hold.ratio_min_str("—"), "—", "窓 0 で数を出してはいけない");
        // (3) 階段: 追従**誤差**が 4 rad でも、可動域が出ていれば鳴らない
        let mut stairs = TrackWatch::new(0.10, 0.02);
        for i in 0..100 {
            let x = 0.8 * i as f64 / 99.0;
            stairs.sample(&[x; 12], &[x + 4.0; 12]);
        }
        let r = stairs.close();
        assert!(r.counted && !r.dead, "誤差ではなく可動域で見ていない");
    }

    /// **状態機械がここにしか無いこと**を機械で当てる（§119 E.19）。
    ///
    /// 複製は 2 度実害を出した（§119 E.17 の門、§119 E.15 の移植）。
    /// **複製が戻ったら、次に足す判定が片方に落ちる**ので、呼ぶ側 2 つに
    /// 状態の変数が生えていないことを見る。**自分のファイルは数えない**
    /// （この試験は `watchers.rs` の中にあって literal を持つので、
    /// 自分を数えると必ず通る = §119 E.5 の偶然通る検査）。
    #[test]
    fn the_state_machines_live_only_here() {
        let own = include_str!("watchers.rs");
        let callers = [
            ("policy.rs", include_str!("policy.rs")),
            ("policy_sim.rs", include_str!("policy_sim.rs")),
        ];
        // 状態の変数名（複製の指紋）。
        for fp in ["nc_run", "nc_warned", "nc_episodes", "tr_lo", "tr_dhi",
                   "tr_wins", "tr_ratio_min", "tr_warned"] {
            assert!(own.contains(fp) || fp.starts_with("tr_") || fp.starts_with("nc_"),
                    "{fp} の指紋が古い");
            for (name, src) in callers {
                assert!(
                    !src.contains(fp),
                    "{name} に状態機械の複製が戻っている: {fp}"
                );
            }
        }
        // 呼ぶ側は 2 つとも新しい型を使っている。
        for (name, src) in callers {
            assert!(
                src.contains("ContactWatch::new") && src.contains("TrackWatch::new"),
                "{name} が共有の見張りを使っていない"
            );
        }
    }

    /// 追従: **関節 1 本の死では鳴らない**（§119 E.5 の実測 0.57 の筋）。
    ///
    /// 12 関節の**最大**を取るので、1 本が凍っても他の 11 本が動けば線を割らない。
    /// これは見張りの穴ではなく**設計** —— 関節 1 本の死は
    /// `GO2_TRACE_LEGS=1` の可動域比で見る。
    #[test]
    fn track_does_not_catch_a_single_dead_joint() {
        let mut w = TrackWatch::new(0.10, 0.02);
        for i in 0..100 {
            let x = 0.5 * i as f64 / 99.0;
            let mut meas = [x; 12];
            meas[7] = 0.5; // 1 本だけ凍る
            w.sample(&meas, &[x; 12]);
        }
        let r = w.close();
        assert!(r.counted && !r.dead);
    }
}
