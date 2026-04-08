import numpy as np
from scipy import stats
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
import warnings


class HELIX:
    """
    HELIX -- Heteroskedasticity Evaluation via Localized Inference and eXtended models.

    An improved heteroskedasticity testing suite that addresses three fundamental
    limitations of the classic Breusch-Pagan test:

        1. Classic Breusch-Pagan  -- linear auxiliary regression, chi-squared p-value
                                     (baseline, validated against statsmodels)
        2. White's Test           -- quadratic + interactions auxiliary regression,
                                     catches nonlinear variance patterns BP misses
        3. Neural BP              -- MLP auxiliary regression + permutation bootstrap,
                                     exact finite-sample p-values, detects any variance structure
        4. Local BP               -- sliding-window BP, reveals *where* variance changes
                                     (no existing global test provides this)

    Parameters
    ----------
    X : array-like, shape (n, p)
        Feature matrix WITHOUT a constant column.
    y : array-like, shape (n,)
        Response vector.
    """

    _NEURAL_BP_MAX_ITER = 500

    def __init__(self, X, y):
        self.X_raw = np.asarray(X, dtype=float)

        if self.X_raw.ndim != 2:
            raise ValueError("X must be a 2D array with shape (n, p).")

        if self.X_raw.shape[0] == 0 or self.X_raw.shape[1] == 0:
            raise ValueError("X must contain at least one row and one feature column.")

        self.y = np.asarray(y, dtype=float).ravel()
        self.n, self.p = self.X_raw.shape

        if self.y.shape[0] != self.n:
            raise ValueError("X and y must have the same number of rows.")

        # Add constant (intercept) for OLS
        self.X = np.column_stack([np.ones(self.n), self.X_raw])
        self.k = self.X.shape[1]  # p + 1

        # Fit OLS
        self.beta, _, _, _ = np.linalg.lstsq(self.X, self.y, rcond=None)
        self.fitted_values = self.X @ self.beta
        self.residuals = self.y - self.fitted_values
        self.resid_sq = self.residuals ** 2

    @staticmethod
    def _r_squared(y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 0.0
        return 1.0 - ss_res / ss_tot

    @staticmethod
    def _lowess(x, y, frac=0.3):
        """Simple LOWESS smoother (no extra dependency)."""
        order = np.argsort(x)
        x_s, y_s = x[order], y[order]
        n = len(x_s)
        h = max(int(np.ceil(frac * n)), 2)
        y_smooth = np.empty(n)
        for i in range(n):
            dists = np.abs(x_s - x_s[i])
            idx = np.argsort(dists)[:h]
            w = (1 - (dists[idx] / (dists[idx].max() + 1e-12)) ** 3) ** 3
            W = np.diag(w)
            A = np.column_stack([np.ones(len(idx)), x_s[idx]])
            AtW = A.T @ W
            try:
                coefs = np.linalg.solve(AtW @ A, AtW @ y_s[idx])
            except np.linalg.LinAlgError:
                coefs = np.linalg.lstsq(A, y_s[idx], rcond=None)[0]
            y_smooth[i] = coefs[0] + coefs[1] * x_s[i]
        # reorder back
        reorder = np.empty_like(order)
        reorder[order] = np.arange(n)
        return y_smooth[reorder]

    def breusch_pagan(self):
        beta_aux = np.linalg.lstsq(self.X, self.resid_sq, rcond=None)[0]
        fitted_sq = self.X @ beta_aux
        r2 = self._r_squared(self.resid_sq, fitted_sq)
        lm_stat = self.n * r2
        p_value = 1.0 - stats.chi2.cdf(lm_stat, df=self.k - 1)
        return {"test": "Breusch-Pagan", "LM": lm_stat, "p_value": p_value}

    def white_test(self):
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_aug = poly.fit_transform(self.X_raw)
        X_aug = np.column_stack([np.ones(self.n), X_aug])
        beta_aux = np.linalg.lstsq(X_aug, self.resid_sq, rcond=None)[0]
        fitted_sq = X_aug @ beta_aux
        r2 = self._r_squared(self.resid_sq, fitted_sq)
        lm_stat = self.n * r2
        p_value = 1.0 - stats.chi2.cdf(lm_stat, df=X_aug.shape[1] - 1)
        return {"test": "White's Test", "LM": lm_stat, "p_value": p_value}

    @classmethod
    def _build_neural_regressor(cls, random_state):
        return MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=cls._NEURAL_BP_MAX_ITER,
            random_state=random_state,
        )

    def neural_bp(self, n_bootstrap=500, random_state=42):
        rng = np.random.RandomState(random_state)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mlp = self._build_neural_regressor(random_state)
            mlp.fit(self.X_raw, self.resid_sq)
        fitted_sq = mlp.predict(self.X_raw)
        observed_r2 = self._r_squared(self.resid_sq, fitted_sq)

        null_r2s = np.empty(n_bootstrap)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(n_bootstrap):
                perm = rng.permutation(self.resid_sq)
                mlp_null = self._build_neural_regressor(random_state + i)
                mlp_null.fit(self.X_raw, perm)
                null_r2s[i] = self._r_squared(perm, mlp_null.predict(self.X_raw))

        p_value = float(np.mean(null_r2s >= observed_r2))
        return {
            "test": "Neural BP",
            "R2": observed_r2,
            "bootstrap_p": p_value,
            "n_bootstrap": n_bootstrap,
        }

    def local_bp(self, window_size=0.3, sort_col=0):
        """
        Run BP in sliding windows along one predictor.

        Parameters
        ----------
        window_size : float
            Fraction of n for each window (default 0.3).
        sort_col : int
            Column index in X_raw to sort on (default 0 = first predictor).
        """
        if not 0 < window_size <= 1:
            raise ValueError("window_size must be in the interval (0, 1].")

        if not 0 <= sort_col < self.p:
            raise ValueError("sort_col must reference a valid column in X.")

        col = self.X_raw[:, sort_col]
        order = np.argsort(col)
        X_sorted = self.X[order]
        resid_sorted = self.resid_sq[order]
        col_sorted = col[order]

        w = max(int(self.n * window_size), self.k + 2)
        if w > self.n:
            raise ValueError(
                "Local BP window size is too large for this sample and would produce no windows."
            )

        step = max(w // 2, 1)

        windows = []
        for i in range(0, self.n - w + 1, step):
            X_win = X_sorted[i : i + w]
            r_win = resid_sorted[i : i + w]
            beta_aux = np.linalg.lstsq(X_win, r_win, rcond=None)[0]
            fitted = X_win @ beta_aux
            r2 = self._r_squared(r_win, fitted)
            lm = w * r2
            p = 1.0 - stats.chi2.cdf(lm, df=self.k - 1)
            center_x = float(col_sorted[i + w // 2])
            windows.append(
                {
                    "window_start": i,
                    "window_center_x": center_x,
                    "LM": float(lm),
                    "p_value": float(p),
                }
            )

        return {"test": "Local BP", "sort_col": sort_col, "windows": windows}

    def plot_diagnostics(self, alpha=0.05, sort_col=0, local_result=None):
        local = local_result if local_result is not None else self.local_bp(sort_col=sort_col)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Heteroskedasticity Diagnostics", fontsize=15, fontweight="bold")

        ax = axes[0, 0]
        ax.scatter(self.fitted_values, self.residuals, alpha=0.5, s=20, color="#2196F3")
        ax.axhline(0, color="red", linestyle="--", linewidth=1)
        trend = self._lowess(self.fitted_values, self.residuals)
        order = np.argsort(self.fitted_values)
        ax.plot(
            self.fitted_values[order],
            trend[order],
            color="#FF5722",
            linewidth=2,
            label="LOWESS",
        )
        ax.set_xlabel("Fitted values")
        ax.set_ylabel("Residuals")
        ax.set_title("Residuals vs Fitted")
        ax.legend()

        ax = axes[0, 1]
        sqrt_abs_resid = np.sqrt(np.abs(self.residuals))
        ax.scatter(
            self.fitted_values, sqrt_abs_resid, alpha=0.5, s=20, color="#4CAF50"
        )
        trend_sl = self._lowess(self.fitted_values, sqrt_abs_resid)
        ax.plot(
            self.fitted_values[order],
            trend_sl[order],
            color="#FF5722",
            linewidth=2,
            label="LOWESS",
        )
        ax.set_xlabel("Fitted values")
        ax.set_ylabel("√|Residuals|")
        ax.set_title("Scale-Location")
        ax.legend()

        ax = axes[1, 0]
        centers = [w["window_center_x"] for w in local["windows"]]
        pvals = [w["p_value"] for w in local["windows"]]
        ax.plot(centers, pvals, "o-", color="#9C27B0", markersize=5, linewidth=1.5)
        ax.axhline(alpha, color="red", linestyle="--", linewidth=1, label=f"alpha = {alpha}")
        for i in range(len(centers)):
            if pvals[i] < alpha:
                left = (
                    centers[i] - (centers[1] - centers[0]) / 2
                    if len(centers) > 1
                    else centers[i] - 0.5
                )
                right = (
                    centers[i] + (centers[1] - centers[0]) / 2
                    if len(centers) > 1
                    else centers[i] + 0.5
                )
                ax.axvspan(left, right, alpha=0.15, color="red")
        ax.set_xlabel(f"X[:, {sort_col}] (window center)")
        ax.set_ylabel("p-value")
        ax.set_title("Local BP p-value Curve")
        ax.set_ylim(-0.02, max(max(pvals) * 1.1, alpha * 3))
        ax.legend()

        ax = axes[1, 1]
        if self.p >= 2:
            sc = ax.scatter(
                self.X_raw[:, 0],
                self.X_raw[:, 1],
                c=np.abs(self.residuals),
                cmap="YlOrRd",
                s=25,
                alpha=0.7,
            )
            ax.set_xlabel("X₁")
            ax.set_ylabel("X₂")
            fig.colorbar(sc, ax=ax, label="|Residual|")
            ax.set_title("Variance Heatmap (|residual| by location)")
        else:
            ax.scatter(
                self.X_raw[:, 0],
                self.resid_sq,
                alpha=0.5,
                s=20,
                color="#FF9800",
            )
            trend_v = self._lowess(self.X_raw[:, 0], self.resid_sq)
            ov = np.argsort(self.X_raw[:, 0])
            ax.plot(
                self.X_raw[:, 0][ov],
                trend_v[ov],
                color="#F44336",
                linewidth=2,
                label="LOWESS",
            )
            ax.set_xlabel("X₁")
            ax.set_ylabel("e²")
            ax.set_title("Squared Residuals vs X₁")
            ax.legend()

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        return fig

    def run_all(self, alpha=0.05, neural_bootstrap=500, sort_col=0):
        bp = self.breusch_pagan()
        wt = self.white_test()

        print("Running Neural BP bootstrap (this may take a minute)...")
        neural = self.neural_bp(n_bootstrap=neural_bootstrap)

        local = self.local_bp(sort_col=sort_col)

        het_windows = sum(1 for w in local["windows"] if w["p_value"] < alpha)
        total_windows = len(local["windows"])

        print()
        print("=" * 60)
        print(f"  HETEROSKEDASTICITY TEST SUITE - RESULTS")
        print("=" * 60)
        print()
        print(f"  {'Test':<20} {'Statistic':>12} {'p-value':>10}   Decision")
        print(f"  {'-'*20} {'-'*12} {'-'*10}   {'-'*15}")

        for t, stat_key in [(bp, "LM"), (wt, "LM")]:
            decision = "REJECT H0" if t["p_value"] < alpha else "Fail to reject"
            print(
                f"  {t['test']:<20} {t[stat_key]:>12.4f} {t['p_value']:>10.4f}   {decision}"
            )

        decision_n = (
            "REJECT H0" if neural["bootstrap_p"] < alpha else "Fail to reject"
        )
        r2_str = f"R2={neural['R2']:.4f}"
        print(
            f"  {'Neural BP':<20} {r2_str:>12} "
            f"{neural['bootstrap_p']:>10.4f}   {decision_n}"
        )

        print()
        print(f"  Local BP: {het_windows}/{total_windows} windows heteroskedastic")
        print(f"  {'-'*56}")
        for w in local["windows"]:
            flag = " *" if w["p_value"] < alpha else ""
            print(
                f"    center={w['window_center_x']:>6.2f}  "
                f"LM={w['LM']:>8.3f}  p={w['p_value']:.4f}{flag}"
            )
        print("=" * 60)

        fig = self.plot_diagnostics(alpha=alpha, sort_col=sort_col, local_result=local)
        plt.show()

        return {"bp": bp, "white": wt, "neural": neural, "local": local, "fig": fig}
