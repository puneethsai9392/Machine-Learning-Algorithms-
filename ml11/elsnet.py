import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

from sklearn.linear_model      import ElasticNet
from sklearn.model_selection   import train_test_split,cross_val_score
from sklearn.preprocessing     import StandardScaler,PolynomialFeatures
from sklearn.pipeline          import Pipeline
from sklearn.metrics           import mean_absolute_error,mean_squared_error,r2_score


np.random.seed(42)
n_samples = 1000
stay_days = np.random.randint(1, 21, n_samples)
tests_count = np.random.randint(1, 26, n_samples)
medicines_count = np.random.randint(2, 51, n_samples)
surgery_cost = np.random.uniform(0, 300000, n_samples)
insurance_cover = np.random.uniform(0, 250000, n_samples)

hospital_bill = (
    stay_days * 4500 +
    tests_count * 1800 +
    medicines_count * 650 +
    surgery_cost -
    insurance_cover +
    np.random.normal(0, 12000, n_samples)
)
hospital_bill = np.maximum(hospital_bill, 1000)

df = pd.DataFrame({
    'stay_days'       : stay_days,
    'tests_count'     : tests_count,
    'medicines_count' : medicines_count,
    'surgery_cost'    : surgery_cost,
    'insurance_cover' : insurance_cover,
    'hospital_bill'   : hospital_bill
    })
print(df.head())

print(df.corr()['hospital_bill'].sort_values(ascending=False))

X=df.drop(columns=['hospital_bill'])
y=df['hospital_bill']

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42)

alphas=[0.001,0.01,0.02,0.05,0.1,0.5,1,5,10,50,100]
l1_ratio=0.5
results={}
for a in alphas:
    pipe=Pipeline([('scaler',StandardScaler()),
                  ('model',ElasticNet(alpha=a, l1_ratio=l1_ratio, max_iter=10000))])
    scores=cross_val_score(pipe,X_train,y_train,cv=5,scoring='r2')
    results[a]=scores.mean()

best_alpha=max(results,key=results.get)
print('Best alpha :',best_alpha)

pipeline=Pipeline([('scaler',StandardScaler()),
                   ('model',ElasticNet(alpha=best_alpha, l1_ratio=l1_ratio, max_iter=10000))])

pipeline.fit(X_train,y_train)

y_train_pred=pipeline.predict(X_train)
y_test_pred=pipeline.predict(X_test)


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
    f'ElasticNet Regression — Hospital Bill Prediction  |  Best alpha = {best_alpha}  |  l1_ratio = {l1_ratio}  |  R2 Test = {test_r2:.4f}',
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
            label=f'Best alpha = {best_alpha}')
ax1.fill_between(list(results.keys()), list(results.values()),
                 alpha=0.10, color=C_TEAL)
labels(ax1, 'Alpha (log scale)', 'Mean CV R2')
title(ax1, '1. Alpha Selection via Cross-Validation')
ax1.legend(fontsize=9)
ax1.grid(True)


ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(y_train, y_train_pred, s=35, alpha=0.55,
            color=C_AMBER, edgecolor='white', lw=0.4, label='Train Data')
ax2.plot([y_min, y_max], [y_min, y_max], lw=2, color=C_ROSE,
         linestyle='--', label='Ideal Fit')
labels(ax2, 'Actual Hospital Bill', 'Predicted Hospital Bill')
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
labels(ax3, 'Actual Hospital Bill', 'Predicted Hospital Bill')
title(ax3, '3. Actual vs Predicted (Test) - Error Colormap')
ax3.legend(fontsize=9)
ax3.grid(True)


ax4 = fig.add_subplot(gs[1, 0])
ax4.scatter(y_test_pred, test_residuals, s=45, alpha=0.65,
            color=C_EMERALD, edgecolors='white', lw=0.4, label='Residuals')
ax4.axhline(y=0,                      lw=2,   linestyle='--', color=C_ROSE,  alpha=0.8, label='Zero Error')
ax4.axhline(y= test_residuals.std(),  lw=1.2, linestyle=':',  color=C_AMBER, label='+1sigma / -1sigma')
ax4.axhline(y=-test_residuals.std(),  lw=1.2, linestyle=':',  color=C_AMBER)
labels(ax4, 'Predicted Hospital Bill', 'Residuals')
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
title(ax6, '6. Q-Q Plot - Normality of Residuals (Test)')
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


ax8 = fig.add_subplot(gs[2, 1])
coef_series = pd.Series(
    pipeline.named_steps['model'].coef_,
    index=X.columns
).sort_values()
bar_colors = [C_ROSE if v == 0 else C_TEAL for v in coef_series.values]
ax8.barh(coef_series.index, coef_series.values,
         color=bar_colors, edgecolor='white', lw=0.5)
ax8.axvline(0, color='#374151', lw=1.2, linestyle='--')
labels(ax8, 'Coefficient Value', 'Feature')
title(ax8, '8. ElasticNet Coefficients')
ax8.grid(True, axis='x')


ax9 = fig.add_subplot(gs[2, 2])
ax9.hist(y_test.values, bins=25, color=C_INDIGO, alpha=0.65,
         edgecolor='white', lw=0.4, label='Actual Bill',    density=True)
ax9.hist(y_test_pred,   bins=25, color=C_AMBER,  alpha=0.65,
         edgecolor='white', lw=0.4, label='Predicted Bill', density=True)
ax9.axvline(y_test.mean(),      color=C_INDIGO, lw=2, linestyle='--')
ax9.axvline(y_test_pred.mean(), color=C_AMBER,  lw=2, linestyle='--')
labels(ax9, 'Hospital Bill', 'Density')
title(ax9, '9. Hospital Bill Distribution - Actual vs Predicted')
ax9.legend(fontsize=9)
ax9.grid(True)

plt.savefig('ElasticNet_Regression_HospitalBill_9Plots.png',
            dpi=180, bbox_inches='tight', facecolor='white')
print('ElasticNet regression 9-plot dashboard saved!')