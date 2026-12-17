"""Human-readable description generated from aggregate metrics, without subject or site keys."""
from pathlib import Path
import json
h=Path(__file__).resolve().parent
o=json.loads((h/'results.json').read_text())
gr=o['groups'];pairs=o['same_people']
def interval(v):
    return f'[{v[0]:+.3f}, {v[1]:+.3f}]'
def coef(d):
    return f"{d['estimate']:+.3f} {interval(d['cluster_ci'])}"
md=['# eICU 统一给药重建与跨院复核','','**结论**　旧面板上的平均优势在新增 340 人中消失。对既往三个任务的评估档案都未覆盖的 10 家医院，ResiWorld 较 EHR-WM 误差更大，但区间跨零。相对 GRU 的误差增加 0.958 mmHg，整院重采样区间在零以上。这是小样本风险信号，尚不能判断是医院差异、患者构成还是输注记录造成。固定患者对比两种截断上限与换算体重扰动后，相对 EHR-WM 的误差差异变化均小，未能解释旧面板到新医院的全部变化。','',
'主终点为提供后续实际记录剂量时预测 2–4 h MAP 的平均绝对误差，单位 mmHg。五个时距先在事件内对有读数的时间求平均，再在患者内平均，最后给患者等权。ResiWorld 和 EHR-WM 按原有协议使用同一批 67 名 MIMIC 校准患者分别校正，GRU 沿用原始读出。全部模型采用种子 1203、1204、1205 的冻结检查点均值，未使用任何 eICU 结局拟合。差为 ResiWorld 减对照，负值为误差更小。括号是 5,000 次配对整院重采样的 95% 百分位区间，同院患者随整院保留。','',
'|人群|院 / 人 / 事件|ResiWorld|EHR-WM|GRU|差 vs EHR-WM|差 vs GRU|',
'|---|---:|---:|---:|---:|---:|---:|']
for k,title in [('fresh_all10','主分析，三个任务档案均未出现的医院'),('fresh_map17','旧 MAP 评估未出现的医院'),('new_patients_known_map_sites','新增患者，旧 MAP 医院'),('new_patient','全部新增患者'),('earlier_patients','既往患者按统一规则'),('all','统一规则全体')]:
    d=gr[k];x=d['MAE']
    md.append(f"|{title}|{d['hospitals']} / {d['n']} / {d['events']}|{x['ResiWorld']:.3f}|{x['EHR-WM']:.3f}|{x['GRU']:.3f}|{coef(d['vs_EHR'])}|{coef(d['vs_GRU'])}|")
d=gr['fresh_all10'];v=d['vs_EHR']
md.extend(['',f"""主分析有 {d['singleton_sites']} 家医院仅 1 人，最大医院 {d['max_site_patients']} 人。ResiWorld 较 EHR-WM 的误差在 {v['macro_wins']}/{d['hospitals']} 家医院更低。医院等权差 {v['macro_site']:+.3f}，区间 {interval(v['macro_cluster_ci'])}。只重采样患者的区间 {interval(v['patient_ci'])}。每次剔除一家医院所得患者等权差范围 {interval(v['leave_site_out'])}。三个种子各自差值为 {', '.join(f'{a:+.3f}' for a in d['seed_difference'])}。""",'',
'各行部分重叠。10 院是 17 院的子集，两者均在新增 340 人之内。新增患者全部采用入科体重换算的绝对给药剂量、且均因后续输注有歧义而截断。医院从既有 MAP、D6 与 R24 评估档案中排除，无法保证在早期数据覆盖统计中从未被查看。属于同一数据库的回顾性医院隔离检验。可以评估记录剂量下的预报迁移，无法支持个体反事实效果或治疗建议。','',
'## 共同患者与规则敏感性','',
'旧三个队列按设计患者互斥，三方交集为零。新分析统一使用有明确单位的正剂量记录，mcg/min 按入科体重折算，mcg/kg/min 直接使用。同一住院不混单位，任一升压药首个正值无下一条或相隔超过 6 h 即截断，起报后 4 h 加 15 min 必须在截断前。对旧版 4,035 次事件逐条核验，4,034 次的所有输入与结局逐字节一致，原始队列有 1 次事件被尾窗要求排除。','',
'|规则变化|共同患者|事件数（变更 / 对照）|ResiWorld MAE 变化|EHR-WM MAE 变化|两模型相对差的变化|',
'|---|---:|---:|---:|---:|---:|'])
for k,title in [('uniform_minus_original','原 120 人统一尾窗'),('3h_minus_6h','3 h 截断 vs 6 h 截断'),('fresh10_3h_minus_6h','主分析中两规则均可评患者'),('kg_085_minus_recorded','换算体重 × 0.85'),('kg_115_minus_recorded','换算体重 × 1.15')]:
    z=pairs[k]
    md.append(f"|{title}|{z['patients']}|{z['events_first']} / {z['events_second']}|{coef(z['changes']['ResiWorld'])}|{coef(z['changes']['EHR-WM'])}|{coef(z['change_RW_minus_EHR'])}|")
md.extend(['','3 h 对 6 h 比较固定患者，但个体贡献的事件可变。体重扰动在同一患者和完全相同的事件上，按比例改变历史与计划中的 NE 剂量和剂量变化，保持 MAP 与其他输入一致。这是针对计量误差的压力测试，无法提供真实用药体重或另一种给药方案的真实血压。','',
'## 不确定性阈值的迁移','',
'沿用 MIMIC 67 人校准集，在 65 名 4 h 可评患者中锁定保留 50% 的总方差阈值。固定 4 h 未校正预测，在有 4 h 标签者中按患者加权。小样本下保留者误差不稳定，筛选后的条件风险不代表全体误差。','',
'|人群|4 h 患者|至少保留一次|加权覆盖率|全部 MAE|保留 MAE|','|---|---:|---:|---:|---:|---:|'])
for k,t in [('fresh_all10','主分析'),('fresh_map17','旧 MAP 评估未出现的医院'),('new_patient','新增患者'),('all','统一规则全体')]:
    a=gr[k]['4h_selective']
    b=a['MAE_uncalibrated_kept']
    b='—' if b is None else f"{b:.3f}"
    md.append(f"|{t}|{a['patients']}|{a['kept_patients']}|{100*a['coverage']:.2f}%|{a['MAE_uncalibrated']:.3f}|{b}|")
md.extend(['','## 复核与复现','',f"CPU 复跑在历史三个完整队列上与原归档各模型 MAE 的最大绝对差为 {max(abs(v) for row in o['check'].values() for v in row.values()):.6f} mmHg。逐项偏差见 results.json 下的 check。",'',
'在本目录使用本地受限 eICU 数据运行 cohort.py、prepare_inputs.py。将 infer.py 和 PRIVATE/inputs.npz 放在已授权服务器既有模型归档的同级新私有目录中，禁用 GPU，限制两核 CPU 运行 infer.py。仅将预测文件 out.npz 放回本地 PRIVATE 后运行 score.py、report.py。结束后清除远端临时输入与预测。汇总不输出患者或医院标识。复现需要项目私有数据和已冻结模型。公开范围仅包括本目录代码与汇总，禁止打包 PRIVATE 子目录。'])
(h/'README.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
