"""Build the full AI Clipper report (RU) as HTML + PDF (headless Chrome)."""
import base64, io, json, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
HP = json.load(open(HERE / 'hp_results.json', encoding='utf-8'))
MODELS = json.load(open(HERE / 'models_results.json', encoding='utf-8')) if (HERE / 'models_results.json').exists() else {}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, GREY, ORANGE, GREEN, RED = '#2a6fdb', '#9aa0a6', '#f29900', '#1e8e3e', '#d93025'


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format='png', dpi=150, bbox_inches='tight'); plt.close(fig)
    return '<img src="data:image/png;base64,%s">' % base64.b64encode(b.getvalue()).decode()


def table(head, rows, bold=()):
    h = ''.join(f'<th>{x}</th>' for x in head)
    body = ''
    for i, r in enumerate(rows):
        cls = ' class="best"' if i in bold else ''
        body += f'<tr{cls}>' + ''.join(f'<td>{x}</td>' for x in r) + '</tr>'
    return f'<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def f3(x):
    return '—' if x is None else (f'{x:.3f}'.rstrip('0').rstrip('.') if isinstance(x, float) else str(x))


# ---------------------------------------------------------------- charts
LC = [(50, .244, .285, .197), (150, .283, .305, .217), (260, .293, .308, .218), (303, .295, .311, .216)]
fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
for k, (t, rnd, pos) in enumerate([('Spearman', -.003, .121), ('mAP@15%', .195, .215), ('топ-10% F1', .106, .119)]):
    ax[k].plot([x[0] for x in LC], [x[k + 1] for x in LC], 'o-', color=BLUE, label='XGBoost, все признаки')
    ax[k].axhline(rnd, ls='--', color=GREY, label='случайно'); ax[k].axhline(pos, ls=':', color=ORANGE, label='только позиция')
    ax[k].set_title(t); ax[k].set_xlabel('видео в обучении'); ax[k].grid(alpha=.3)
ax[0].legend(fontsize=7)
CH_LC = png(fig)

ABL = [('позиция', .121, .215), ('+звук', .23, .281), ('+речь', .217, .268), ('+чат', .095, .223),
       ('+лица', .193, .25), ('+картинка', .192, .253), ('все', .295, .309)]
DROP = [('звук', .274, .293), ('речь', .279, .30), ('чат', .292, .31), ('лица', .283, .305),
        ('картинка', .28, .305), ('позиция', .248, .307)]
fig, ax = plt.subplots(1, 2, figsize=(10, 2.6))
ax[0].bar([a[0] for a in ABL], [a[1] for a in ABL], color=[ORANGE] + [BLUE] * 5 + [GREEN])
ax[0].set_title('Spearman: позиция + одна группа'); ax[0].axhline(0, color='k', lw=.5)
ax[1].bar([d[0] for d in DROP], [d[1] - .295 for d in DROP], color=RED)
ax[1].set_title('Spearman: падение, если убрать группу'); ax[1].axhline(0, color='k', lw=.5)
for a in ax: a.tick_params(axis='x', labelsize=8); a.grid(axis='y', alpha=.3)
CH_ABL = png(fig)

# hyper-parameter sweep: one panel per parameter
base = HP['base']
groups = {}
for name, r in HP.items():
    if name == 'base' or ',' in name: continue
    p, v = name.split('=')
    groups.setdefault(p, []).append((float(v), r))
BASEV = {'n_estimators': 300, 'max_depth': 6, 'learning_rate': .05, 'subsample': .8, 'colsample_bytree': .8,
         'min_child_weight': 1, 'reg_lambda': 1}
fig, ax = plt.subplots(2, 4, figsize=(11, 4.6)); ax = ax.ravel()
for i, (p, pts) in enumerate(groups.items()):
    pts = sorted(pts + [(BASEV[p], base)], key=lambda x: x[0])
    xs = [x for x, _ in pts]
    ax[i].plot(xs, [r['spearman'] for _, r in pts], 'o-', color=BLUE, label='Spearman')
    ax[i].plot(xs, [r['mAP15'] for _, r in pts], 's-', color=GREEN, label='mAP@15%')
    ax[i].axvline(BASEV[p], color=ORANGE, ls=':', lw=1)
    ax[i].set_title(p); ax[i].grid(alpha=.3)
    if p in ('n_estimators', 'learning_rate', 'min_child_weight', 'reg_lambda'): ax[i].set_xscale('log')
ax[0].legend(fontsize=7)
for j in range(len(groups), len(ax)): ax[j].axis('off')
fig.tight_layout()
CH_HP = png(fig)

# ---------------------------------------------------------------- tables
T_PAPER = table(
    ['Модель', 'Данные / проверка', 'F1 (шоты+рюкзак 15%)', 'mAP@50%', 'mAP@15%', 'Kendall τ', 'Spearman ρ'],
    [['<b>Наша: XGBoost, все признаки</b>', '379 видео, 5-fold по видео', '0.547', '0.645', '0.309', '0.207', '0.295'],
     ['Наша: трансформер на всю волну', '379 видео, 5-fold', '—', '0.593', '0.258', '—', '0.186'],
     ['Наша: только позиция в видео', '379 видео, 5-fold', '0.511', '0.565', '0.215', '0.085', '0.121'],
     ['Случайно', '379 видео', '0.480', '0.519', '0.195', '−0.002', '−0.003'],
     ['MR.HiSum: PGL-SUM (лучшая в статье)', '31 892 видео, тест 2 000', '0.559', '0.616', '0.275', '0.097*', '0.141*'],
     ['MR.HiSum: VASNet', 'то же', '0.553', '0.587', '0.253', '—', '—'],
     ['MR.HiSum: SL-module', 'то же', '0.553', '0.586', '0.250', '—', '—'],
     ['MR.HiSum: DSNet', 'то же', '0.508', '0.573', '0.244', '—', '—'],
     ['MR.HiSum: iPTNet', 'то же', '0.505', '0.555', '0.227', '—', '—'],
     ['A2Summ (CVPR 2023)*', 'MR.HiSum', '—', '0.632', '0.323', '0.121', '0.172'],
     ['CSTA (CVPR 2024)*', 'MR.HiSum', '—', '0.634', '0.304', '0.128', '0.185'],
     ['SummDiff (2025)*', 'MR.HiSum', '—', '0.654', '0.338', '0.175', '0.238'],
     ['TripleSumm / TSMD (2026, картинка+звук+текст)', 'MR.HiSum', '—', '≈0.70', '0.35–0.42', '≈0.26', '0.35–0.36']],
    bold=(0,))

T_LC = table(['Видео в обучении', 'Spearman', 'Kendall', 'mAP@50%', 'mAP@15%', 'топ-10% F1', 'F1 (шоты+рюкзак)'],
             [['50', '0.244', '0.169', '0.624', '0.285', '0.197', '0.539'],
              ['150', '0.283', '0.198', '0.641', '0.305', '0.217', '0.548'],
              ['260', '0.293', '0.205', '0.645', '0.308', '0.218', '0.549'],
              ['303 (все, 80% от 379)', '0.295', '0.207', '0.645', '0.311', '0.216', '0.549']], bold=(3,))

T_ABL = table(['Набор признаков', 'Spearman', 'mAP@15%', 'топ-10% F1', 'F1 (шоты+рюкзак)'],
              [['Все признаки', '0.295', '0.309', '0.217', '0.547'],
               ['Позиция + звук', '0.230', '0.281', '0.196', '0.535'],
               ['Позиция + речь', '0.217', '0.268', '0.177', '0.532'],
               ['Позиция + лица', '0.193', '0.250', '0.160', '0.529'],
               ['Позиция + картинка', '0.192', '0.253', '0.166', '0.519'],
               ['Позиция + чат', '0.095', '0.223', '0.128', '0.505'],
               ['Все без звука', '0.274', '0.293', '0.201', '0.545'],
               ['Все без речи', '0.279', '0.300', '0.213', '0.545'],
               ['Все без лиц', '0.283', '0.305', '0.213', '0.543'],
               ['Все без картинки', '0.280', '0.305', '0.211', '0.549'],
               ['Все без чата', '0.292', '0.310', '0.217', '0.548'],
               ['Все без позиции', '0.248', '0.307', '0.212', '0.545']], bold=(0,))

T_FACE = table(['Группа видео', 'Видео', 'Spearman', 'mAP@15%', 'топ-10% F1', 'F1 (шоты+рюкзак)'],
               [['Все', '379', '0.293', '0.310', '0.217', '0.548'],
                ['Без лица (&lt;10% кадров)', '64', '0.316', '0.313', '0.213', '0.433'],
                ['Смешанные (10–50%)', '105', '0.300', '0.310', '0.217', '0.562'],
                ['С лицом (≥50%)', '210', '0.282', '0.309', '0.218', '0.576']])

T_T3 = table(['Набор признаков (99 видео, 5-fold)', 'Spearman', 'топ-10% F1'],
             [['A: 18 базовых признаков', '0.189', '0.193'], ['B: базовые + CLIP + CLAP', '0.217', '0.196'],
              ['C: только CLIP + CLAP', '0.139', '0.174'], ['D: базовые + CLIP (картинка)', '0.213', '0.203'],
              ['E: базовые + CLAP (звук)', '0.213', '0.206'], ['Случайно', '−0.005', '0.105']], bold=(1,))

T_HISUM = table(['Модель (MR.HiSum, 1 729 видео, тест 200)', 'PR-AUC', 'Moment F1', 'Spearman'],
                [['XGBoost', '0.298', '0.375', '0.031'], ['Logistic regression', '0.293', '0.420', '0.005'],
                 ['MLP (GPU)', '0.289', '0.399', '0.075'], ['Случайно', '0.263', '0.523', '0.010']])

ORDER = ['base'] + [k for k in HP if k != 'base']
hp_rows = []
for k in ORDER:
    r = HP[k]
    d = r['spearman'] - base['spearman']
    hp_rows.append([('<b>базовая (используется)</b>' if k == 'base' else k), f3(r['spearman']),
                    ('' if k == 'base' else f'{d:+.3f}'), f3(r['kendall']), f3(r['mAP50']), f3(r['mAP15']),
                    f3(r['top10_F1']), f3(r['sumF1_knap']), f"{r['sec']} с"])
T_HP = table(['Конфигурация (меняется 1 параметр)', 'Spearman', 'Δ', 'Kendall', 'mAP@50%', 'mAP@15%', 'топ-10% F1',
              'F1 (рюкзак)', 'время'], hp_rows, bold=(0,))
best_name = max(HP, key=lambda k: HP[k]['spearman'])
best = HP[best_name]

m_rows = [['<b>XGBoost (регрессия, 300 деревьев)</b>', f3(base['spearman']), f3(base['kendall']), f3(base['mAP50']),
           f3(base['mAP15']), f3(base['top10_F1']), f3(base['sumF1_knap'])]]
for k, r in MODELS.items():
    m_rows.append([k] + [f3(r[c]) if c in r else '—' for c in ('spearman', 'kendall', 'mAP50', 'mAP15', 'top10_F1', 'sumF1_knap')])
MODELS4 = json.load(open(HERE / 'models4_results.json', encoding='utf-8')) if (HERE / 'models4_results.json').exists() else {}
for k, r in MODELS4.items():
    m_rows.append([k + ' <i>(новое)</i>'] + [f3(r[c]) if c in r else '—' for c in ('spearman', 'kendall', 'mAP50', 'mAP15', 'top10_F1', 'sumF1_knap')])
m_rows.append(['Трансформер на всю волну (2 слоя, GPU, ранее)', '0.186', '—', '0.593', '0.258', '0.179', '—'])
m_rows.append(['Случайно', '−0.003', '−0.002', '0.519', '0.195', '0.106', '0.480'])
T_MODELS = table(['Модель (те же 379 видео, 5-fold, те же 110 признаков)', 'Spearman', 'Kendall', 'mAP@50%',
                  'mAP@15%', 'топ-10% F1', 'F1 (рюкзак)'], m_rows, bold=(0,))

STEPS = json.load(open(HERE / 'steps_results.json', encoding='utf-8')) if (HERE / 'steps_results.json').exists() else {}
T_STEPS, CH_STEPS = '<p><i>(считается)</i></p>', ''
if STEPS:
    rows, prev = [], None
    for k, r in STEPS.items():
        d = '' if prev is None or k.startswith('0') else f"{r['spearman'] - prev:+.3f}"
        rows.append([k, str(r.get('n_feat', '—')), f3(r['sumF1_knap']), f3(r['mAP50']), f3(r['mAP15']),
                     f3(r['kendall']), f3(r['spearman']), d])
        if not k.startswith('0'): prev = r['spearman']
    rows.append(['Статья MR.HiSum, PGL-SUM (для сравнения)', '1 024+128 (YT-8M)', '0.559', '0.616', '0.275', '0.097', '0.141', ''])
    T_STEPS = table(['Шаг', 'Признаков', 'F1 (рюкзак)', 'mAP@50%', 'mAP@15%', 'Kendall', 'Spearman', 'Δ Spearman'],
                    rows, bold=(len(rows) - 2,))
    ks = [k for k in STEPS if not k.startswith('0')]
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
    xs = range(1, len(ks) + 1)
    ax[0].plot(xs, [STEPS[k]['spearman'] for k in ks], 'o-', color=BLUE, label='Spearman')
    ax[0].plot(xs, [STEPS[k]['kendall'] for k in ks], 's-', color=ORANGE, label='Kendall')
    ax[0].axhline(.141, ls='--', color=RED, lw=1, label='PGL-SUM ρ (статья)')
    ax[1].plot(xs, [STEPS[k]['mAP50'] for k in ks], 'o-', color=BLUE, label='mAP@50%')
    ax[1].plot(xs, [STEPS[k]['mAP15'] for k in ks], 's-', color=GREEN, label='mAP@15%')
    ax[1].axhline(.616, ls='--', color=BLUE, lw=1); ax[1].axhline(.275, ls='--', color=GREEN, lw=1)
    ax[1].text(len(ks), .616, ' PGL-SUM', va='bottom', ha='right', fontsize=7)
    ax[1].text(len(ks), .275, ' PGL-SUM', va='bottom', ha='right', fontsize=7)
    for a in ax:
        a.set_xticks(list(xs)); a.set_xticklabels([k.split('.')[0] for k in ks]); a.set_xlabel('шаг'); a.grid(alpha=.3); a.legend(fontsize=7)
    CH_STEPS = png(fig)

def jload(name):
    p = HERE / name
    return json.load(open(p, encoding='utf-8')) if p.exists() else {}


def g(r, k):
    return f3(r[k]) if k in r and r[k] is not None else '—'


def sweep_table(res, base_key, title):
    if not res:
        return '<p><i>(считается)</i></p>'
    b = res.get(base_key)
    rows = []
    for k, r in res.items():
        d = '' if (b is None or k == base_key) else f"{r['spearman'] - b['spearman']:+.3f}"
        rows.append([('<b>базовая</b>' if k == base_key else k), g(r, 'spearman'), d, g(r, 'kendall'), g(r, 'mAP50'),
                     g(r, 'mAP15'), g(r, 'top10_F1'), g(r, 'sumF1_knap'), g(r, 'tol1_F1')])
    return table([title, 'Spearman', 'Δ', 'Kendall', 'mAP@50%', 'mAP@15%', 'топ-10% F1', 'F1 (рюкзак)', 'F1 ±1'], rows, bold=(0,))


HP2 = jload('hp2_results.json')
MLP_R = {k.split(' ', 1)[1]: v for k, v in HP2.items() if k.startswith('MLP ')}
ET_R = {k.split(' ', 1)[1]: v for k, v in HP2.items() if k.startswith('ET ')}
T_HP_MLP = sweep_table(MLP_R, 'base', 'MLP: что меняли')
T_HP_ET = sweep_table(ET_R, 'base', 'ExtraTrees: что меняли')
HP3 = {k: ({**v, 'top10_F1': v['top10']} if 'top10' in v else v) for k, v in jload('hp3_results.json').items()}
T_HP_TR = sweep_table(HP3, 'base', 'Трансформер: что меняли')


def best_of(res):
    return max(res, key=lambda k: res[k]['spearman']) if res else None


ALLHP_ROWS = [
    ['<b>XGBoost (регрессия)</b> — на сайте', 'n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, hist',
     f"reg_lambda=100 → {HP['reg_lambda=100']['spearman']:.3f}" if 'reg_lambda=100' in HP else '—', f3(base['spearman'])],
    ['XGBRanker (pairwise)', 'те же параметры, objective=rank:pairwise, группы = видео', '—',
     g(MODELS.get('XGBRanker pairwise', {}), 'spearman')],
    ['ExtraTrees', 'n_estimators=200, min_samples_leaf=20, max_features=0.5',
     (lambda k: f"{k} → {f3(ET_R[k]['spearman'])}" if k else '—')(best_of(ET_R)), g(MODELS.get('ExtraTrees 200', {}), 'spearman')],
    ['RandomForest', 'n_estimators=200, min_samples_leaf=20, max_features=0.5', '—', g(MODELS.get('RandomForest 200', {}), 'spearman')],
    ['Ridge (линейная)', 'alpha=10, StandardScaler', '—', g(MODELS.get('Ridge (linear)', {}), 'spearman')],
    ['MLP (нейросеть на кусках)', 'слои (128, 64), ReLU, Adam, lr=1e-3, alpha(L2)=1e-3, batch=200, early_stopping, max_iter=60',
     (lambda k: f"{k} → {f3(MLP_R[k]['spearman'])}" if k else '—')(best_of(MLP_R)), g(MODELS.get('MLP 128-64', {}), 'spearman')],
    ['Трансформер (нейросеть на всё видео)', 'd_model=64, 4 головы, FF=128, 2 слоя, dropout=0.1, AdamW lr=1e-3, wd=1e-2, 80 эпох, 100 бакетов, loss MSE+(1−Pearson), 3 сида',
     (lambda k: f"{k} → {f3(HP3[k]['spearman'])}" if k else '—')(best_of(HP3)), g(HP3.get('base', {}), 'spearman')],
]
import ast, re as _re
HP4 = {}
for line in (HERE / 'hp4.log').read_text(encoding='utf-8').splitlines() if (HERE / 'hp4.log').exists() else []:
    m = _re.match(r'^(MLP|ET|LGB) (.+?) (\{.*\})$', line.strip())
    if m:
        HP4.setdefault(m.group(1), {})[m.group(2)] = ast.literal_eval(m.group(3))
HP4_BASE = {'MLP': HP2.get('MLP base'), 'ET': HP2.get('ET base'), 'LGB': HP4.get('LGB', {}).get('base')}


def hp4_table(kind, title):
    res = HP4.get(kind, {})
    if not res:
        return '<p><i>(считается)</i></p>'
    b = HP4_BASE[kind]
    rows = []
    if kind != 'LGB' and b:
        rows.append(['<b>базовая</b> (из 5.2/5.3)', f3(b['spearman']), '', f3(b['mAP15']), f3(b['top10_F1']), f"{int(b['sec'])} с"])
    bestk = max(res, key=lambda k: res[k]['spearman'])
    for k, r in res.items():
        d = '' if (b is None or (kind == 'LGB' and k == 'base')) else f"{r['spearman'] - b['spearman']:+.3f}"
        name = '<b>базовая</b>' if k == 'base' else k
        if k == bestk:
            name = f'<b>{name} ← лучшая</b>'
        rows.append([name, f3(r['spearman']), d, f3(r['mAP15']), f3(r['top10_F1']), f"{r['sec']} с"])
    return table([title, 'Spearman', 'Δ к базовой', 'mAP@15%', 'топ-10% F1', 'время (5 фолдов)'], rows, bold=(0,))


T_HP4_MLP = hp4_table('MLP', 'MLP: что меняли (расширенный подбор)')
T_HP4_ET = hp4_table('ET', 'ExtraTrees: что меняли (расширенный подбор)')
T_HP4_LGB = hp4_table('LGB', 'LightGBM: что меняли')
M4 = MODELS4
ALLHP_ROWS += [
    ['LightGBM <i>(новое)</i>', 'n_estimators=300, learning_rate=0.05, num_leaves=63, max_depth=6, subsample=0.8, colsample_bytree=0.8',
     'n_estimators=800 + learning_rate=0.02 → 0.299', g(M4.get('LightGBM 300', {}), 'spearman')],
    ['CatBoost <i>(новое)</i>', 'iterations=300, depth=6, learning_rate=0.05', '—', g(M4.get('CatBoost 300', {}), 'spearman')],
    ['HistGradientBoosting <i>(новое)</i>', 'max_iter=300, learning_rate=0.05, max_depth=6', '—', g(M4.get('HistGradientBoosting 300', {}), 'spearman')],
    ['Logistic Regression <i>(новое)</i>', 'класс «кусок в топ-15% видео», C=1, StandardScaler; ранжируем по вероятности', '—',
     g(M4.get('Logistic Regression (top-15% class)', {}), 'spearman')],
    ['Lasso / ElasticNet <i>(новое)</i>', 'alpha=1e-3 (ElasticNet: l1_ratio=0.5), StandardScaler', '—', g(M4.get('Lasso (alpha=1e-3)', {}), 'spearman')],
    ['Linear SVR <i>(новое)</i>', 'C=0.1, StandardScaler', '—', g(M4.get('Linear SVR (C=0.1)', {}), 'spearman')],
    ['kNN <i>(новое)</i>', 'k=50 соседей, веса по расстоянию, StandardScaler', '—', g(M4.get('kNN (k=50)', {}), 'spearman')],
]
for r in ALLHP_ROWS:
    if r[0].startswith('MLP') and HP4.get('MLP'):
        k = max(HP4['MLP'], key=lambda k: HP4['MLP'][k]['spearman']); r[2] = f"{k} → {f3(HP4['MLP'][k]['spearman'])}"
    if r[0] == 'ExtraTrees' and HP4.get('ET'):
        allet = {**ET_R, **HP4['ET']}; k = max(allet, key=lambda k: allet[k]['spearman']); r[2] = f"{k} → {f3(allet[k]['spearman'])}"
T_ALLHP = table(['Модель', 'Гиперпараметры (базовые)', 'Лучший вариант подбора → Spearman', 'Spearman (база)'], ALLHP_ROWS, bold=(0,))

DIAGRAM = (HERE / 'diagram.svg').read_text(encoding='utf-8')
CSS = (HERE / 'style.css').read_text(encoding='utf-8')
body = (HERE / 'body.html').read_text(encoding='utf-8')
for k, v in dict(T_PAPER=T_PAPER, T_LC=T_LC, T_ABL=T_ABL, T_FACE=T_FACE, T_T3=T_T3, T_HISUM=T_HISUM, T_HP=T_HP,
                 T_MODELS=T_MODELS, CH_LC=CH_LC, T_HP_MLP=T_HP_MLP, T_HP_ET=T_HP_ET, T_HP_TR=T_HP_TR, T_ALLHP=T_ALLHP, T_HP4_MLP=T_HP4_MLP, T_HP4_ET=T_HP4_ET, T_HP4_LGB=T_HP4_LGB,
                 HP4_TEXT=(HERE / 'hp4_text.html').read_text(encoding='utf-8') if (HERE / 'hp4_text.html').exists() else '', MODELS4_TEXT=(HERE / 'models4_text.html').read_text(encoding='utf-8') if (HERE / 'models4_text.html').exists() else '',
                 HP_NN_TEXT=(HERE / 'hp_nn_text.html').read_text(encoding='utf-8') if (HERE / 'hp_nn_text.html').exists() else '', T_STEPS=T_STEPS, CH_STEPS=CH_STEPS,
                 STEPS_TEXT=(HERE / 'steps_text.html').read_text(encoding='utf-8') if (HERE / 'steps_text.html').exists() else '',
                 HP_TEXT=(HERE / 'hp_text.html').read_text(encoding='utf-8') if (HERE / 'hp_text.html').exists() else '', CH_ABL=CH_ABL, CH_HP=CH_HP, DIAGRAM=DIAGRAM,
                 BEST_HP=f'{best_name}: Spearman {best["spearman"]:.3f}, mAP@15% {best["mAP15"]:.3f}').items():
    body = body.replace('{{' + k + '}}', v)
html = f'<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><title>AI Clipper — полный отчёт</title><style>{CSS}</style></head><body>{body}</body></html>'
out = HERE / 'AI_Clipper_full_report.html'
out.write_text(html, encoding='utf-8')
chrome = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
pdf = HERE / 'AI_Clipper_full_report.pdf'
subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}',
                out.resolve().as_uri()], check=True, timeout=120)
print('ok', pdf, pdf.stat().st_size)
