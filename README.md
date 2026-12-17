# ICU 循环恢复力与世界模型实验结果

本仓库汇集 MIMIC 与 eICU 上的循环动力学、调药后生命体征推演、持续脱药（R24）、低血压提前报警（D6）和模拟机制判别实验。各目录提供队列、拟合、校准或评测的汇总结果；工程验证和中止的试验分别标示。不同日期、模板面板或数据划分的结果应在各自协议下解读。

[论文阶段总结](experiments/2026-12-05-full-revision/ICU%E5%BE%AA%E7%8E%AF%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B_%E9%98%B6%E6%AE%B5%E6%80%BB%E7%BB%93%E4%B8%8E%E5%9F%BA%E7%BA%BF%E5%AF%B9%E7%85%A7_2026-12-05.md) 记录当前 M1–M5 设计、各阶段主结果与论文结论。[M1–M5 基线报告](BASELINE_REPORT.md) 汇总各基线覆盖的任务、MIMIC 与 eICU 主指标、患者配对区间及 M5 的模拟对照。

[ResiWorld 实验总览](RESIWORLD_SUMMARY_20261217.md) 汇总双时间尺度辨识、给药响应、患者内回升、临床预警和跨院复核，并区分实际照护下的血压回升与严格恢复审计。

## 12 月 18 日 · 四路径回放与预测分歧

[三项预设分析与补充诊断](experiments/2026-12-18-resiworld-replay/README.md) 以 32,768 名模拟患者的方案差真值、22,789 个实际调药起报点和 3,806 个减药时间模板检验回放、筛选与恢复测量。调药对齐回放的模拟误差较原版降约 0.21%，未超过 GRU。原路径分歧含筛选信息，但未显示相对简单筛选规则的稳定优势。

## 12 月 17 日 · 机制辨识、方案差与跨院验证

[六项补充实验](experiments/2026-12-17-resiworld-review6/README.md) 对齐了模拟器、学习模型和理想观察者。15 个条件中 ResiWorld 的轨迹相对误差均在 20% 内，方案间差异有 8 个条件达标。另报告恢复标签敏感性、调药前负对照和 eICU 新医院结果。临床比较未显示稳定的跨院优势。

## 12 月 17 日 · 延迟录入监督与时间对齐的世界模型

完整模型在 440 对患者内调药事件上的响应差 MAE 为 8.864 mmHg，原模型为 8.871 mmHg。657 对严格配对的恢复判别率为 73.22%，三变量参照为 73.29%。[实验与方法](experiments/2026-12-17-clock-aware-rollouts/) · [配对区间](experiments/2026-12-17-clock-aware-rollouts/clock.png)

## 12 月 17 日 · 观察性数据的调药响应辨识能力

6,484 次调药中有 1,463 次出现调药前血压延迟录入。同一患者相似动作的 373 对事件中，两次 MAP 变化平均相差 8.46 mmHg。个体敏感性在真实记录中未显示稳定增益，较强的模拟信号可以被找回。[诊断报告](experiments/2026-12-17-response-identifiability/) · [诊断图](experiments/2026-12-17-response-identifiability/diagnostics.png)

## 12 月 17 日 · 调药响应差异监督与患者特异性药物敏感性

联合模型的 2–4 小时预测方案差从 0.268 增至 0.384 mmHg。患者内响应差 MAE 从 8.871 变为 8.866 mmHg，严格恢复判别率为 73.01%，三变量参照为 73.29%。[完整比较](experiments/2026-12-17-action-response-gain/) · [指标图](experiments/2026-12-17-action-response-gain/action_gain.png)

## 12 月 17 日 · 四路径药效扣除与恢复状态判别

在 188 名患者的 657 对严格匹配事件中，扣除历史复调的模型估计影响后，纵向模型排序逐对不变，判别率为 71.57%。三变量逻辑回归为 73.29%。[方法与结果](experiments/2026-12-17-intervention-aware-recovery/) · [配对比较图](experiments/2026-12-17-intervention-aware-recovery/matched.png)

## 12 月 17 日 · 患者内恢复状态纵向更新

在三变量逻辑回归基础上加入既往调药反应，总体 AUROC 从 0.73227 升至 0.73429，严格匹配判别率从 73.29% 降至 71.57%。仅用历史背景的对照 AUROC 为 0.73446。尚未发现纵向血压响应的独立增益。[方法与结果](experiments/2026-12-17-longitudinal-recovery/) · [模型对照表](experiments/2026-12-17-longitudinal-recovery/scorecard.csv)

## 12 月 17 日 · 患者内动态恢复力排序

在严格匹配的 188 名患者、657 对事件上，加入排序损失的动态模型判别率为 72.82%，关闭排序为 72.64%，三变量逻辑回归为 73.29%。排序损失尚未显示稳定收益。[结果和方法](experiments/2026-12-17-within-patient-ranking/) · [配对判别图](experiments/2026-12-17-within-patient-ranking/rank.png)

## 12 月 17 日 · 恢复状态判别与轻量对照

在 2,865 次明确下降的事件上，加入双向调整、两条条件轨迹和时间监督后，75 分钟判别 AUROC 从 0.72798 提升到 0.73008。固定公式达到 0.72980，尚无证据将增益归因于学习到的代偿机制。[实验报告与配对区间](experiments/2026-12-17-rebound-discrimination/) · [模型对照图](experiments/2026-12-17-rebound-discrimination/discrimination.png)

## 12 月 17 日 · 恢复力表型与代偿反馈

原模拟网格 270 个条件中，3 个通过合并判据，均未通过逐方案检查。另 144 个探索性条件中发现 7 个有混合停药结局的候选。MIMIC-IV 减停药后，代偿分支使回升 Brier 从 0.21023 升至 0.21301，保留原模型。[实验报告和数据](experiments/2026-12-17-resilience-feedback/) · [恢复时间与配对区间](experiments/2026-12-17-resilience-feedback/recovery.png)

## 12 月 16 日 · 机制辨识与个体化预测

双时间尺度模拟中，270 个有历史扰动和中间信号的条件里，15 个在两轮中均表现出机制难分、轨迹误差较低、个体化收益有限。另用新样本检验方案差值，仅 8 个条件达到相同的合并误差标准。真实队列没有机制标签，单独报告历史分层。[实验设计、复现代码与结果](experiments/2026-12-16-identifiability-regions/) · [结果图](experiments/2026-12-16-identifiability-regions/regions.png)

## 12 月 16 日 · ResiWorld 生理响应与恢复预测

在 22,789 次调药事件上，2–4 小时 MAP 预测 MAE 为原模型 8.0794、群体共享系数 8.0743、层次化个体模型 8.0744 mmHg。个体化没有稳定超过共享模型。本轮保留原模型。[六轮实验与汇总复核](experiments/2026-12-16-resiworld/) · [层次化模型及消融](experiments/2026-12-16-resiworld/hierarchical/)

## 12 月 7 日 · 剂量替换与减药后恢复的可测性

在 MIMIC 预留集 1,707 人、22,789 个可评 MAP 片段中，仅把后续 NE 换成起报前剂量使 2–4 小时 MAE 增加 0.021 mmHg（配对 95% 区间 0.004–0.037）。减药专用账本中，3,806 对匹配起点记录到 2 次伪起点回升和 1 次真实减量回升，连续分数仅在 5 名开发患者和 2 名预留患者中可计算。[动作配对、恢复分母和区间](experiments/2026-12-07-action-recovery/)

## 12 月 7 日 · R24、D6 和 M5 的恢复力基线

三项任务各增加了三个独立恢复力基线。MIMIC 上，R24 新读出的 Brier 为 0.20250，原 M3 为 0.20212。D6 从 160 增至 163 个提前检出，配对区间跨零。M5 新读出在固定时点的 AUROC 为 0.73877，EHR-WM 为 0.71375；另一批 213 名随机时点模板上分别为 0.70102 和 0.69179。四个模拟评测的普通组与严格等价组高置信比例点估计均达到预设目标。[三项任务、覆盖率及配对区间](experiments/2026-12-07-resilience-readouts/)

## 12 月 7 日 · eICU 多医院复核

在三个患者互斥的 eICU 队列评测 369 名患者的调药后 MAP。稳定时融合患者自身 MAP 后，总体误差分别变化 −0.001、−0.146 和 −0.041 mmHg，三个区间均跨零。新增绝对剂量队列中，M3 的 R24 平均概率从 39.76% 校正至 11.06%，患者等权实测为 11.27%；留一医院校准后的 Brier 为 0.11305，其他医院发生率基线为 0.11118。192 维 M4 在当地校准后提前检出 4/52 个事件，实际每百在险患者日误报 9.40 次。[队列、基线及完整对照](experiments/2026-12-07-eicu-map-clinical-transport/)

## 12 月 7 日 · 冻结新版 M5-E 的置信度校准

M4 定版为 192 维。M5-E 在 87 名模板上拟合一个集成后温度（0.895894），在三个模拟评测面板上都观察到普通组高置信覆盖率至少 5%、严格等价组高置信比例至多 5%。另取的 213 名患者模板中，普通组从 2.62% 升至 5.79%（患者级 95% 区间 4.62%–7.04%），等价组从 1.02% 升至 2.58%（1.72%–3.52%）。普通组的高置信判断从 60 对、7 错增加至 122 对、26 错。[校准对照与完整计数](experiments/2026-12-07-m5-e-confidence-calibration/)

## 12 月 6 日 · 192 维 M4 与新版 E

D6 已切换至 192 维 GRU 整模。在 MIMIC 当地两折校准、实际每百在险患者日约 10 次误报时，提前至少两小时检出 160/3,157 个事件，EHR-WM 和 Health-WM 分别为 120 和 128。另用 213 名模板重新生成随机改变时点模拟，新版 E 的普通组 AUROC 为 0.70244，EHR-WM 为 0.69268。沿用此前校准阈值时，新版 E 的等价组高置信比例为 5.95%。[完整复核](experiments/2026-12-06-m4-192-m5-e-validation/)

## 此前 81 人面板的 M5 波动项消融

在同一批 81 名留出患者模板上，随机移动模拟机制改变时点。每个模型按三个种子分别校准，再平均预测概率。严格等价组和普通组各含 972 条轨迹。把严格等价组高置信数固定为 48 后，普通组的结果如下。

| 模型 | 高置信判对 | 高置信判错 |
|---|---:|---:|
| 原 E | 44 | 12 |
| MAP 波动权重减半 | 51 | 11 |
| 移除 MAP 波动项 | 73 | 13 |
| EHR-WM | 52 | 5 |

移除版相对原 E 多判对 29 条（患者配对 95% 区间 +3 至 +54），相对 EHR-WM 多判对 21 条（−7 至 +46）。在固定 80% 置信线下，原先关注的 8 条恢复慢轨迹全部退出高置信误判，改判正确数为 0。这批模板参与了误差发现，结果属于回顾性比较。

## 实验索引

目录按实验日期排列。完整判别依据、各随机种子结果及配对不确定性以相应实验目录为准。

- 2026-11-26 · [eicu audit](experiments/2026-11-26-eicu-audit/)
- 2026-11-26 · [stage a](experiments/2026-11-26-stage-a/)
- 2026-11-26 · [stage b](experiments/2026-11-26-stage-b/)
- 2026-11-27 · [rule review](experiments/2026-11-27-rule-review/)
- 2026-11-27 · [stage b10 server](experiments/2026-11-27-stage-b10-server/)
- 2026-11-27 · [stage b11a server](experiments/2026-11-27-stage-b11a-server/)
- 2026-11-27 · [stage b2](experiments/2026-11-27-stage-b2/)
- 2026-11-27 · [stage b3](experiments/2026-11-27-stage-b3/)
- 2026-11-27 · [stage b4](experiments/2026-11-27-stage-b4/)
- 2026-11-27 · [stage b5](experiments/2026-11-27-stage-b5/)
- 2026-11-27 · [stage b6](experiments/2026-11-27-stage-b6/)
- 2026-11-27 · [stage b7](experiments/2026-11-27-stage-b7/)
- 2026-11-27 · [stage b8](experiments/2026-11-27-stage-b8/)
- 2026-11-27 · [B8 工程复核](experiments/2026-11-27-stage-b8-engineering-metrics/)
- 2026-11-27 · [stage b9 server](experiments/2026-11-27-stage-b9-server/)
- 2026-11-28 · [stage b11b server](experiments/2026-11-28-stage-b11b-server/)
- 2026-11-29 · [B11b GPU 完整路径工程验证](experiments/2026-11-29-stage-b11b-full-gpu/)
- 2026-11-29 · [B11b GPU 工程测试](experiments/2026-11-29-stage-b11b-gpu/)
- 2026-11-29 · [B11b M3 联合拟合，中止记录](experiments/2026-11-29-stage-b11b-m3-joint/)
- 2026-11-29 · [stage b11b m3 pilot](experiments/2026-11-29-stage-b11b-m3-pilot/)
- 2026-11-29 · [stage b11b m3 revision](experiments/2026-11-29-stage-b11b-m3-revision/)
- 2026-11-30 · [clinical v22 pilot](experiments/2026-11-30-clinical-v22-pilot/)
- 2026-11-30 · [stage b11 m2 pilot](experiments/2026-11-30-stage-b11-m2-pilot/)
- 2026-12-02 · [clinical v23 abcd r24](experiments/2026-12-02-clinical-v23-abcd-r24/)
- 2026-12-02 · [clinical v23 development](experiments/2026-12-02-clinical-v23-development/)
- 2026-12-03 · [d6 threshold loss](experiments/2026-12-03-d6-cpu-pilot/)
- 2026-12-03 · [四组输入的两层 GRU96 与小模型](experiments/2026-12-03-m1-gru96-four-groups/)
- 2026-12-03 · [R24 从头训练与预训练微调](experiments/2026-12-03-m1-gru96-r24-paired/)
- 2026-12-03 · [M1 初次预训练与多视角机制判别](experiments/2026-12-03-m1-pretrain-and-mechanism/)
- 2026-12-03 · [M1 两阶段预训练，50 轮](experiments/2026-12-03-m1-two-stage/)
- 2026-12-03 · [sample label audit](experiments/2026-12-03-sample-label-audit/)
- 2026-12-03 · [p01 stage1](experiments/2026-12-03-stage1-p0-p1/)
- 2026-12-03 · [stage2 bc 015](experiments/2026-12-03-stage2-bc-p015/)
- 2026-12-03 · [stage2 bd p0](experiments/2026-12-03-stage2-bd-p0/)
- 2026-12-04 · [d6 missed markers](experiments/2026-12-04-d6-missed-perfusion/)
- 2026-12-04 · [d6 r24 error analysis](experiments/2026-12-04-d6-r24-error-analysis/)
- 2026-12-04 · [d6 urine ablation](experiments/2026-12-04-d6-urine-ablation/)
- 2026-12-04 · [full blueprint](experiments/2026-12-04-full-blueprint/)
- 2026-12-04 · [vnext full](experiments/2026-12-04-full-model-250w/)
- 2026-12-04 · [final integrated](experiments/2026-12-04-integrated-model/)
- 2026-12-04 · [m1 m2 grid](experiments/2026-12-04-m1-m2-grid/)
- 2026-12-04 · [m2 fourpath pilot](experiments/2026-12-04-m2-fourpath-pilot/)
- 2026-12-04 · [scaling](experiments/2026-12-04-model-scaling/)
- 2026-12-04 · [r24 history](experiments/2026-12-04-r24-history-ablation/)
- 2026-12-04 · [scaling baselines](experiments/2026-12-04-scaling-baselines/)
- 2026-12-04 · [stage1 external baselines](experiments/2026-12-04-stage1-external-baselines/)
- 2026-12-05 · [full revision](experiments/2026-12-05-full-revision/)
- 2026-12-06 · [M5 与 CEM、EHR-WM 基线](experiments/2026-12-06-m5-cem/)
- 2026-12-06 · [M5 高置信误判诊断与共有偏移校正](experiments/2026-12-06-m5-confidence/)
- 2026-12-06 · [M5 的 MAP 波动权重减半与移除](experiments/2026-12-06-m5-mapsd-ablation/)
- 2026-12-06 · [M5 随机改变时点，A–E 五组对照](experiments/2026-12-06-m5-random-onset/)
- 2026-12-06 · [随机改变时点下 E 与 EHR-WM 配对比较](experiments/2026-12-06-m5-random-onset-ehr/)
- 2026-12-06 · [M1–M5 与跨领域世界模型的基线比较](experiments/2026-12-06-world-clinical/)
- 2026-12-06 · [192 维 M4 和新版 E 的 213 人验证](experiments/2026-12-06-m4-192-m5-e-validation/)
- 2026-12-07 · [新版 M5-E 置信度校准与患者互斥面板复核](experiments/2026-12-07-m5-e-confidence-calibration/)
- 2026-12-07 · [eICU 新患者、用药单位与临床终点的跨院验证](experiments/2026-12-07-eicu-map-clinical-transport/)

仓库提供实验级汇总。患者模板、逐条临床预测、数据分片和由受限数据拟合的模型文件保存在受控环境中。[PhysioNet 派生数据与模型共享说明](https://physionet.org/news/post/mimic-derived-datasets-models/)

[结果目录文件清单与 SHA-256](results-manifest.json)
