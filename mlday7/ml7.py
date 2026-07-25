import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.linear_model     import Ridge
from sklearn.preprocessing    import StandardScaler, PolynomialFeatures
from sklearn.pipeline         import Pipeline
from sklearn.metrics          import mean_squared_error, mean_absolute_error, r2_score



np.random.seed(42)
n_samples = 500

area        = np.random.randint(500,  4000, n_samples)
bedrooms    = np.random.randint(1,    6,    n_samples)
age         = np.random.randint(1,    50,   n_samples)
distance_km = np.random.uniform(1,    30,   n_samples)
floor       = np.random.randint(1,    20,   n_samples)

noise = np.random.normal(0, 15000, n_samples)
price = (
      120  * area
    + 8000 * bedrooms
    - 500  * age
    - 3000 * distance_km
    + 1500 * floor
    + 0.02 * area ** 2
    - 200  * age * distance_km
    + noise + 50000
)
price = np.clip(price, 50000, 2000000)

df = pd.DataFrame({
    'area'       : area,
    'bedrooms'   : bedrooms,
    'age'        : age,
    'distance_km': distance_km,
    'floor'      : floor,
    'price'      : price
})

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
print(df.corr()['price'].sort_values(ascending=False))

print(f"\nThe shape of the dataset is: {df.shape}")

X = df.drop(columns=['price'])
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



alphas  = [0.01, 0.1, 1, 10, 50, 100, 200, 500, 1000, 5000]
results = {}

for alpha in alphas:
    mdl = Pipeline([
        ('scaler', StandardScaler()),
        ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge',  Ridge(alpha=alpha))
    ])
    scores = cross_val_score(mdl, X_train, y_train, cv=5, scoring='r2')
    results[alpha] = scores.mean()

for alpha, score in results.items():
    print(f"Alpha = {alpha:<8}, Mean R² = {score:.4f}")

best_alpha = max(results, key=results.get)
print(f"\nBest Alpha : {best_alpha}")
print(f"Best Mean R²: {results[best_alpha]:.4f}")



model = Pipeline([
    ('scaler', StandardScaler()),
    ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
    ('ridge',  Ridge(alpha=best_alpha))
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
for fet, coef_ in zip(poly_feature_names, model.named_steps['ridge'].coef_):
    print(f'{fet:<35}: {coef_:.4f}')
print(f"the model intercept is       : {model.named_steps['ridge'].intercept_:.2f}")
print('-' * 60)

test_residuals  = y_test  - y_test_pred
train_residuals = y_train - y_train_pred

print('Test residuals  mean :', test_residuals.mean())
print('Test residuals  std  :', test_residuals.std())
print('Train residuals mean :', train_residuals.mean())
print('Train residuals std  :', train_residuals.std())



PALETTE   = 'coolwarm'
C_PURPLE  = '#7c3aed'
C_ORANGE  = '#f97316'
C_BLUE    = '#3b82f6'
C_GREEN   = '#10b981'
C_RED     = '#ef4444'
C_VIOLET  = '#a855f7'
C_TEAL    = '#14b8a6'
C_AMBER   = '#f59e0b'
BG        = '#f8fafc'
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
    f'Ridge Regression — House Price Prediction  |  Best α = {best_alpha}  |  R² Test = {test_r2:.4f}',
    fontsize=16, fontweight='bold', y=0.98, color='#1e293b'
)

def title(ax, t):
    ax.set_title(t, fontsize=TITLE_FS, fontweight='bold', color='#1e293b', pad=10)
def labels(ax, x, y):
    ax.set_xlabel(x, fontsize=LABEL_FS, fontweight='bold', color='#475569')
    ax.set_ylabel(y, fontsize=LABEL_FS, fontweight='bold', color='#475569')

y_min, y_max = y.min(), y.max()



ax1 = fig.add_subplot(gs[0, 0])
ax1.semilogx(list(results.keys()), list(results.values()),
             marker='o', color=C_PURPLE, lw=2.2, markersize=7,
             markerfacecolor='white', markeredgewidth=2)
ax1.axvline(best_alpha, color=C_RED, linestyle='--', lw=1.8,
            label=f'Best α = {best_alpha}')
ax1.fill_between(list(results.keys()), list(results.values()),
                 alpha=0.08, color=C_PURPLE)
labels(ax1, 'Alpha (log scale)', 'Mean CV R²')
title(ax1, '1. Alpha Selection via Cross-Validation')
ax1.legend(fontsize=9)
ax1.grid(True)




ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(y_train, y_train_pred, s=35, alpha=0.55,
            color=C_ORANGE, edgecolor='white', lw=0.4, label='Train Data')
ax2.plot([y_min, y_max], [y_min, y_max], lw=2, color=C_RED,
         linestyle='--', label='Ideal Fit')
labels(ax2, 'Actual Price', 'Predicted Price')
title(ax2, '2. Actual vs Predicted (Train)')
ax2.legend(fontsize=9)
ax2.grid(True)



ax3 = fig.add_subplot(gs[0, 2])
sc = ax3.scatter(y_test, y_test_pred, s=50, alpha=0.75,
                 c=np.abs(test_residuals), cmap='RdYlGn_r',
                 edgecolor='white', lw=0.4, label='Test Data')
plt.colorbar(sc, ax=ax3, label='|Error|', pad=0.02)
ax3.plot([y_min, y_max], [y_min, y_max], lw=2, color=C_RED,
         linestyle='--', label='Ideal Fit')
labels(ax3, 'Actual Price', 'Predicted Price')
title(ax3, '3. Actual vs Predicted (Test) — Error Heatmap')
ax3.legend(fontsize=9)
ax3.grid(True)



ax4 = fig.add_subplot(gs[1, 0])
ax4.scatter(y_test_pred, test_residuals, s=45, alpha=0.65,
            color=C_GREEN, edgecolors='white', lw=0.4, label='Residuals')
ax4.axhline(y=0, lw=2, linestyle='--', color=C_RED, alpha=0.8, label='Zero Error')
ax4.axhline(y= test_residuals.std(),  lw=1.2, linestyle=':', color=C_AMBER, label='+1σ / -1σ')
ax4.axhline(y=-test_residuals.std(),  lw=1.2, linestyle=':', color=C_AMBER)
labels(ax4, 'Predicted Price', 'Residuals')
title(ax4, '4. Residuals vs Predicted (Test)')
ax4.legend(fontsize=9)
ax4.grid(True)



ax5 = fig.add_subplot(gs[1, 1])
ax5.hist(train_residuals, bins=30, color=C_VIOLET,
         edgecolor='white', lw=0.5, alpha=0.85, label='Train Residuals', density=True)
mu, std = train_residuals.mean(), train_residuals.std()
xr = np.linspace(train_residuals.min(), train_residuals.max(), 200)
ax5.plot(xr, stats.norm.pdf(xr, mu, std), color=C_RED, lw=2.2, label='Normal Curve')
ax5.axvline(0, color=C_AMBER, lw=1.8, linestyle='--', label='Zero')
labels(ax5, 'Residuals', 'Density')
title(ax5, '5. Residual Distribution + Normal Curve (Train)')
ax5.legend(fontsize=9)
ax5.grid(True)


ax6 = fig.add_subplot(gs[1, 2])
(osm, osr), (slope, intercept, _) = stats.probplot(test_residuals, dist='norm')
ax6.scatter(osm, osr, s=30, color=C_TEAL, edgecolors='white', lw=0.4, alpha=0.8)
ax6.plot(osm, slope * np.array(osm) + intercept, color=C_RED, lw=2.2)
labels(ax6, 'Theoretical Quantiles', 'Sample Quantiles')
title(ax6, '6. Q-Q Plot — Normality of Residuals (Test)')
ax6.grid(True)


ax7 = fig.add_subplot(gs[2, 0])
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, ax=ax7, annot=True, fmt='.2f',
    cmap='coolwarm', center=0, linewidths=0.6,
    linecolor='white', annot_kws={'size': 9, 'weight': 'bold'},
    cbar_kws={'shrink': 0.8}
)
title(ax7, '7. Feature Correlation Heatmap')



ax8 = fig.add_subplot(gs[2, 1])
coef_series = pd.Series(
    model.named_steps['ridge'].coef_,
    index=poly_feature_names
).abs().sort_values(ascending=False).head(10)
colors_bar = [C_PURPLE if v > coef_series.mean() else C_BLUE for v in coef_series.values]
bars = ax8.barh(coef_series.index[::-1], coef_series.values[::-1],
                color=colors_bar[::-1], edgecolor='white', lw=0.5)
ax8.axvline(coef_series.mean(), color=C_RED, lw=1.5,
            linestyle='--', label=f'Mean = {coef_series.mean():,.0f}')
labels(ax8, '|Coefficient|', 'Feature')
title(ax8, '8. Top 10 Ridge Coefficients (|value|)')
ax8.legend(fontsize=9)
ax8.grid(True, axis='x')


ax9 = fig.add_subplot(gs[2, 2])
ax9.hist(y_test.values,  bins=30, color=C_BLUE,   alpha=0.65,
         edgecolor='white', lw=0.4, label='Actual Price',    density=True)
ax9.hist(y_test_pred,    bins=30, color=C_ORANGE, alpha=0.65,
         edgecolor='white', lw=0.4, label='Predicted Price', density=True)
ax9.axvline(y_test.mean(),      color=C_BLUE,   lw=2, linestyle='--')
ax9.axvline(y_test_pred.mean(), color=C_ORANGE, lw=2, linestyle='--')
labels(ax9, 'Price', 'Density')
title(ax9, '9. Price Distribution — Actual vs Predicted')
ax9.legend(fontsize=9)
ax9.grid(True)

plt.savefig('Ridge_Regression_9Plots.png',
            dpi=180, bbox_inches='tight', facecolor='white')
print('Ridge regression 9-plot dashboard saved!')