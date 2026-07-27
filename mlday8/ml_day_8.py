import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.linear_model     import Lasso
from sklearn.preprocessing    import StandardScaler, PolynomialFeatures
from sklearn.pipeline         import Pipeline
from sklearn.metrics          import mean_squared_error, mean_absolute_error, r2_score


df=pd.read_csv(r'C:\Users\Hp\Documents\simple_linear_day1\mlday8\student_performance.csv')
print("Dataset saved as student_performance.csv")

print("-" * 50)
print("First 5 rows of the dataset")
print("-" * 50)
print(df.head())

print("-" * 50)
print("Explore the dataset")
print("-" * 50)
print(df.info())

print("-" * 50)
print("Number of null values")
print("-" * 50)
print(df.isnull().sum())

print("-" * 50)
print("Dataset description")
print("-" * 50)
print(df.describe())

print("-" * 50)
print("Correlation matrix")
print("-" * 50)
print(df.corr()['final_score'].sort_values(ascending=False))

print(f"\nThe shape of the dataset is: {df.shape}")

X = df.drop(columns=['final_score'])
y = df['final_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------alpha selection via CV ----------
alphas  = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50]
results = {}

for alpha in alphas:
    mdl = Pipeline([
        ('scaler', StandardScaler()),
        ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
        ('lasso',  Lasso(alpha=alpha, max_iter=10000))
    ])
    scores = cross_val_score(mdl, X_train, y_train, cv=5, scoring='r2')
    results[alpha] = scores.mean()

for alpha, score in results.items():
    print(f"Alpha = {alpha:<8}, Mean R² = {score:.4f}")

best_alpha = max(results, key=results.get)
print(f"\nBest Alpha : {best_alpha}")
print(f"Best Mean R²: {results[best_alpha]:.4f}")

# ------------- final model ----------------
model = Pipeline([
    ('scaler', StandardScaler()),
    ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
    ('lasso',  Lasso(alpha=best_alpha, max_iter=10000))
])
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred  = model.predict(X_test)

def evalute(y_true, y_pred, label):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    print('-' * 60)
    print('Model evalution metrics -->', label)
    print('-' * 60)
    print('mean_absolute_error     :', mae)
    print('mean_squared_error      :', mse)
    print('root_mean_squared_error :', rmse)
    print('r2_score                :', r2)
    return mae, mse, rmse, r2

test_mae,  test_mse,  test_rmse,  test_r2  = evalute(y_test,  y_test_pred,  'Test_data')
train_mae, train_mse, train_rmse, train_r2 = evalute(y_train, y_train_pred, 'Train_data')

print()
print('-' * 60)
poly_feature_names = model.named_steps['poly'].get_feature_names_out(X.columns)
zero_coef = 0
for fet, coef_ in zip(poly_feature_names, model.named_steps['lasso'].coef_):
    print(f'{fet:<35}: {coef_:.4f}')
    if coef_ == 0: zero_coef += 1
print(f"the model intercept is       : {model.named_steps['lasso'].intercept_:.2f}")
print(f"Features zeroed out by Lasso : {zero_coef} / {len(poly_feature_names)}")
print('-' * 60)

test_residuals  = y_test  - y_test_pred
train_residuals = y_train - y_train_pred

print('Test residuals  mean :', test_residuals.mean())
print('Test residuals  std  :', test_residuals.std())
print('Train residuals mean :', train_residuals.mean())
print('Train residuals std  :', train_residuals.std())


C_TEAL    = '#0d9488'
C_EMERALD = '#059669'
C_ROSE    = '#e11d48'
C_AMBER   = '#d97706'
C_INDIGO  = '#4f46e5'
C_CYAN    = '#0891b2'
C_LIME    = '#65a30d'
C_FUCHSIA = '#a21caf'
BG        = '#f0fdf4'
TITLE_FS  = 12
LABEL_FS  = 10

plt.rcParams.update({
    'font.family'      : 'DejaVu Sans',
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.facecolor'   : BG,
    'figure.facecolor' : 'white',
    'grid.alpha'       : 0.35,
    'grid.linewidth'   : 0.7,
})

fig = plt.figure(figsize=(20, 24))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)

fig.suptitle(
    f'Lasso Regression — Student Score Prediction  |  Best α = {best_alpha}  |  R² Test = {test_r2:.4f}',
    fontsize=16, fontweight='bold', y=0.98, color='#134e4a'
)

def title(ax, t):
    ax.set_title(t, fontsize=TITLE_FS, fontweight='bold', color='#134e4a', pad=10)
def labels(ax, x, yy):
    ax.set_xlabel(x,  fontsize=LABEL_FS, fontweight='bold', color='#374151')
    ax.set_ylabel(yy, fontsize=LABEL_FS, fontweight='bold', color='#374151')

y_min, y_max = y.min(), y.max()



ax1 = fig.add_subplot(gs[0, 0])
ax1.semilogx(list(results.keys()), list(results.values()),
             marker='o', color=C_TEAL, lw=2.2, markersize=7,
             markerfacecolor='white', markeredgewidth=2)
ax1.axvline(best_alpha, color=C_ROSE, linestyle='--', lw=1.8,
            label=f'Best α = {best_alpha}')
ax1.fill_between(list(results.keys()), list(results.values()),
                 alpha=0.10, color=C_TEAL)
labels(ax1, 'Alpha (log scale)', 'Mean CV R²')
title(ax1, '1. Alpha Selection via Cross-Validation')
ax1.legend(fontsize=9)
ax1.grid(True)


ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(y_train, y_train_pred, s=35, alpha=0.55,
            color=C_AMBER, edgecolor='white', lw=0.4, label='Train Data')
ax2.plot([y_min, y_max], [y_min, y_max], lw=2, color=C_ROSE,
         linestyle='--', label='Ideal Fit')
labels(ax2, 'Actual Score', 'Predicted Score')
title(ax2, '2. Actual vs Predicted (Train)')
ax2.legend(fontsize=9)
ax2.grid(True)


ax3 = fig.add_subplot(gs[0, 2])
sc = ax3.scatter(y_test, y_test_pred, s=50, alpha=0.75,
                 c=np.abs(test_residuals), cmap='YlOrRd',
                 edgecolor='white', lw=0.4, label='Test Data')
plt.colorbar(sc, ax=ax3, label='|Error|', pad=0.02)
ax3.plot([y_min, y_max], [y_min, y_max], lw=2, color=C_ROSE,
         linestyle='--', label='Ideal Fit')
labels(ax3, 'Actual Score', 'Predicted Score')
title(ax3, '3. Actual vs Predicted (Test) — Error Colormap')
ax3.legend(fontsize=9)
ax3.grid(True)


ax4 = fig.add_subplot(gs[1, 0])
ax4.scatter(y_test_pred, test_residuals, s=45, alpha=0.65,
            color=C_EMERALD, edgecolors='white', lw=0.4, label='Residuals')
ax4.axhline(y=0,                      lw=2,   linestyle='--', color=C_ROSE,  alpha=0.8, label='Zero Error')
ax4.axhline(y= test_residuals.std(),  lw=1.2, linestyle=':',  color=C_AMBER, label='+1σ / -1σ')
ax4.axhline(y=-test_residuals.std(),  lw=1.2, linestyle=':',  color=C_AMBER)
labels(ax4, 'Predicted Score', 'Residuals')
title(ax4, '4. Residuals vs Predicted (Test)')
ax4.legend(fontsize=9)
ax4.grid(True)


ax5 = fig.add_subplot(gs[1, 1])
ax5.hist(train_residuals, bins=30, color=C_CYAN,
         edgecolor='white', lw=0.5, alpha=0.80, label='Train Residuals', density=True)
mu, std = train_residuals.mean(), train_residuals.std()
xr = np.linspace(train_residuals.min(), train_residuals.max(), 200)
ax5.plot(xr, stats.norm.pdf(xr, mu, std), color=C_ROSE, lw=2.2, label='Normal Curve')
ax5.axvline(0, color=C_AMBER, lw=1.8, linestyle='--', label='Zero')
labels(ax5, 'Residuals', 'Density')
title(ax5, '5. Residual Distribution + Normal Curve (Train)')
ax5.legend(fontsize=9)
ax5.grid(True)


ax6 = fig.add_subplot(gs[1, 2])
(osm, osr), (slope, intercept, _) = stats.probplot(test_residuals, dist='norm')
ax6.scatter(osm, osr, s=30, color=C_INDIGO, edgecolors='white', lw=0.4, alpha=0.8)
ax6.plot(osm, slope * np.array(osm) + intercept, color=C_ROSE, lw=2.2)
labels(ax6, 'Theoretical Quantiles', 'Sample Quantiles')
title(ax6, '6. Q-Q Plot — Normality of Residuals (Test)')
ax6.grid(True)


ax7 = fig.add_subplot(gs[2, 0])
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, ax=ax7, annot=True, fmt='.2f',
    cmap='BrBG', center=0, linewidths=0.6,
    linecolor='white', annot_kws={'size': 9, 'weight': 'bold'},
    cbar_kws={'shrink': 0.8}
)
title(ax7, '7. Feature Correlation Heatmap')

# ── 8. Lasso Coefficients — zero vs nonzero ───────────────
ax8 = fig.add_subplot(gs[2, 1])
coef_series_full = pd.Series(
    model.named_steps['lasso'].coef_,
    index=poly_feature_names
).sort_values()
bar_colors = [C_ROSE if v == 0 else C_TEAL for v in coef_series_full.values]
ax8.barh(coef_series_full.index, coef_series_full.values,
         color=bar_colors, edgecolor='white', lw=0.5)
ax8.axvline(0, color='#374151', lw=1.2, linestyle='--')
labels(ax8, 'Coefficient Value', 'Feature')
title(ax8, '8. Lasso Coefficients (Teal=Active, Rose=Zeroed)')
ax8.grid(True, axis='x')

# ── 9. Score Distribution — Actual vs Predicted ──────────
ax9 = fig.add_subplot(gs[2, 2])
ax9.hist(y_test.values, bins=25, color=C_INDIGO, alpha=0.65,
         edgecolor='white', lw=0.4, label='Actual Score',    density=True)
ax9.hist(y_test_pred,   bins=25, color=C_AMBER,  alpha=0.65,
         edgecolor='white', lw=0.4, label='Predicted Score', density=True)
ax9.axvline(y_test.mean(),      color=C_INDIGO, lw=2, linestyle='--')
ax9.axvline(y_test_pred.mean(), color=C_AMBER,  lw=2, linestyle='--')
labels(ax9, 'Score', 'Density')
title(ax9, '9. Score Distribution — Actual vs Predicted')
ax9.legend(fontsize=9)
ax9.grid(True)

plt.savefig('Data_set Lasso_Regression_9Plots.png',
            dpi=180, bbox_inches='tight', facecolor='white')
print('Lasso regression 9-plot dashboard saved!')