"""ICC 160 例生存预测：路径、字段与全局常量。

唯一输入：data/ICC_cohort_deidentified_160.xlsx（sheet "数据"）。
所有中间结果写入 code/PRIVATE，所有表图写入 saved_results。
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
from pathlib import Path
import numpy as np

CODE = Path(__file__).resolve().parent
REPO_ROOT = CODE.parent
RAW = REPO_ROOT / 'data' / 'ICC_cohort_deidentified_160.xlsx'
RAW_SHA256 = None  # Optional SHA-256 lock when reproducing on institutional dataset
PRIVATE = CODE / 'PRIVATE'
OUT = CODE / 'output'
TABLES = OUT / 'tables'
FIGS = OUT / 'figures'

SEED = 20260926
HORIZONS = np.array([365., 548., 730.])          # 12/18/24 个月
OUTCOMES = ['OS', 'PFS']

# 43 个固定输入字段（39 个治疗前 + 早期PR + 3 个疗后变化率），顺序即编码顺序
FIELDS = [
    '性别', '初治年龄', 'ECOG PS', 'BMI', '肝硬化，是1/否0', 'HBV', 'Anti-HBeAg', 'Anti-HBcAg',
    '修_基线CA199', '基线CEA（ng/ml，以5.0为界）', 'TBIL(µmol/L，21.0为界)', 'DBIL(µmol/L，4.0为界)',
    'ALT（> 40U/L）', 'AST（> 40U/L）', 'ALB（< 35 g/L）', '临床分期1，2，3，4',
    '基线CRP(mg/L)_修centerAandClini', '用药_ICI类别', '用药_化疗骨架', '用药_靶向类别',
    '最大径-初始CM', '影像可疑淋巴结转移-初始-是1/否0', '靶病灶肝外器官', '基线靶病灶总和',
    '肿瘤数量', '卫星结节', '影像门脉瘤栓', '影像大血管侵犯', '肿瘤位置(最大病灶)', '肝包膜下',
    '形态规则', '边界清', '瘤周胆管扩张', '肝包膜皱缩', '动脉期强化', '动脉期瘤周强化',
    '整体强化模式', '内部血管', '内部坏死',
    'CA199_变化率', 'CEA_变化率', 'CRP_变化率', '早期RECIST 1.1-PR1',
]
POST = FIELDS[-4:]
CONTINUOUS = ['初治年龄', 'BMI', '修_基线CA199', '基线CEA（ng/ml，以5.0为界）', 'TBIL(µmol/L，21.0为界)',
              'DBIL(µmol/L，4.0为界)', 'ALT（> 40U/L）', 'AST（> 40U/L）', 'ALB（< 35 g/L）',
              '最大径-初始CM', '基线靶病灶总和', '基线CRP(mg/L)_修centerAandClini',
              'CA199_变化率', 'CEA_变化率', 'CRP_变化率']
LOG1P = ['修_基线CA199', '基线CEA（ng/ml，以5.0为界）', 'TBIL(µmol/L，21.0为界)', 'DBIL(µmol/L，4.0为界)',
         'ALT（> 40U/L）', 'AST（> 40U/L）', '基线CRP(mg/L)_修centerAandClini']
# 衍生字段 <- 原始列
RAW_COLUMN = {'用药_ICI类别': 'PD-1/PD-L1', '用药_化疗骨架': '化疗方案分类',
              '用药_靶向类别': '抗血管/靶向药物', '靶病灶肝外器官': '基线靶病灶',
              'CA199_变化率': 'CA19-9变化率', 'CEA_变化率': 'CEA变化率', 'CRP_变化率': 'CRP变化率'}
CHEMO = {'GC（吉西他滨+顺铂）': 'GC', 'SOX（替吉奥+奥沙利铂）': 'SOX', 'GEMOX（吉西他滨+奥沙利铂）': 'GEMOX',
         'CAPOX（卡培他滨+奥沙利铂）': 'CAPOX', '无化疗': '无化疗'}
SMALL_TKI = {'仑伐替尼', '阿帕替尼', '呋喹替尼', '安罗替尼', '瑞戈非尼', '培米替尼'}

# 工作流注册表
SELECTORS = ['All', 'LASSO', 'ENet', 'RFE_Cox', 'RFE_RSF']
LEARNERS = ['cox', 'ridge', 'lasso', 'enet', 'rsf', 'extra', 'gbs', 'xgb_cox', 'xgb_aft', 'svm']
TREE_LEARNERS = {'rsf', 'extra', 'gbs', 'xgb_cox', 'xgb_aft'}
AUTO = 'Auto-selected workflow'
STEPCOX = 'UniCox_StepBackward'
MAIN = {'OS': 'RFE_Cox -> xgb_cox', 'PFS': 'All -> extra'}
PFS_ALT = 'RFE_RSF -> extra'

SEL_PREFIX = {'All': '', 'LASSO': 'LASSO + ', 'ENet': 'ENet + ', 'RFE_Cox': 'RFE-Cox + ', 'RFE_RSF': 'RFE-RSF + '}
ALG_NAME = {'cox': 'Cox', 'ridge': 'Ridge Cox', 'lasso': 'LASSO-Cox', 'enet': 'Elastic-net Cox',
            'rsf': 'RSF', 'extra': 'Extra survival trees', 'gbs': 'GBM', 'xgb_cox': 'XGBoost(Cox)',
            'xgb_aft': 'XGBoost(AFT)', 'svm': 'Survival-SVM'}
SIMPLE_NAME = {'ALB_margin_score': 'Albumin + margin score', 'Early_PR': 'Early PR only',
               'UniTop5_Ridge': 'In-fold top 5 + ridge Cox', 'UniTop10_Ridge': 'In-fold top 10 + ridge Cox',
               'ALBI_score': 'ALBI score (continuous)', 'ALBI_ECOG_CA199': 'ALBI + ECOG + CA19-9',
               'Pretreat39_Main': 'Pretreatment-only (39 vars, primary family)',
               'Pretreat39_Top10_Ridge': 'Pretreatment-only top 10 + ridge Cox'}


def label(workflow):
    """论文中使用的工作流显示名。"""
    if workflow == AUTO:
        return 'Complete selection workflow'
    if workflow == STEPCOX:
        return 'UniCox + backward StepCox'
    if ' -> ' in workflow:
        sel, alg = workflow.split(' -> ')
        return SEL_PREFIX[sel] + ALG_NAME[alg]
    return SIMPLE_NAME.get(workflow, workflow)
