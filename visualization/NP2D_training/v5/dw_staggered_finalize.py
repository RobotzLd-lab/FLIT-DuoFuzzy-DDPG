"""Publish the local usage guide only after timing and actual-window review."""
from pathlib import Path
import shutil
import dw_staggered as s


def main():
    s.setup();out=s.RUN/'delivery'
    proof=s.read(out/'final_verification.json');ui=s.read(out/'ui_checks/verification.json')
    assert proof['all_passed'] and len(proof['repetitions'])==5
    assert ui['image_review_complete'] and ui['all_windows_passed'] and len(ui['runs'])==4
    protected=s.read(s.RUN/'protected_sha256.json')
    assert all(s.sha(Path(p))==h for p,h in protected.items())
    root=s.ROOT/'visualization';rel='NP2D_training/runs/dw2_staggered_v4_screen'
    guide=(out/'DW2Duse.md').read_text().replace('(../verification.json)',f'({rel}/verification.json)').replace('(selected_paths.png)',f'({rel}/delivery/selected_paths.png)')
    (root/'DW2Duse.md').write_text(guide)
    header='''# DW2D 当前演示：错位窄缝版（2026-11-23）

按最新要求将缝宽从 0.04 减至 **0.02**，四道墙的开口上下错位。逐墙开口中心为 `[-0.22,0.13]`、`[-0.12,0.24]`、`[-0.23,0.12]`、`[-0.11,0.25]`；保留每墙两个可选开口与 DW 隔墙结构。原生 DividingWalls 参数只支持平齐开口，因此新图通过固定矩形障碍后端实现，场景名为 `staggeredDividingWalls2D`，没有修改规划算法或界面代码。

固定地图 `s05`、四算法共同 seed `232006`、展示窗口 `0.30 s`、播放倍率 `0.01`。五轮实际可视化数据线程逐轮复测均满足 **FLIT > FIT > EIT > RRTC**：FLIT 首解 0.0726–0.0782 s，FIT 0.1291–0.1401 s，EIT 0.1623–0.1774 s；RRTC 五轮均在窗口内无解。所有已显示路径通过原生碰撞检查。FLIT 实际 B 序列为 48、71、91、88、75，ψK 和邻居 K 持续变化，规则输出重算通过。

本次复用原 DW 第 384 回合模型，权重未变，没有新增训练。原训练场景与新部署场景分别记录在模型侧文件中。四个实际 EGL 窗口已检查并审阅图像，保留原算法名/cost 图、规则面板与回放样式；不等同于用户桌面人工验收。RR/NP、旧 DW 配置及生产二进制共 67 项保护文件校验通过。

- 直接复制运行：[DW2Duse.md](DW2Duse.md)。
- 地图及第一轮实际路径：[selected_paths.png](NP2D_training/runs/dw2_staggered_v4_screen/delivery/selected_paths.png)。
- 验证记录：[verification.json](NP2D_training/runs/dw2_staggered_v4_screen/verification.json)。
- 旧平齐地图入口：[旧 DW 使用说明](NP2D_training/runs/dw2_rank_v3_screen/delivery/DW2Duse.md)。

这是经过地图与 seed 筛选的演示，计时会随负载变化，不代表普遍性能结论。失败候选及筛选原始记录保留在新运行目录中。以下原平齐 DW 结果为历史记录。

'''
    for name in ['model.md','v2d.md']:
        p=root/name;original=p.read_text()
        if not original.startswith(header.splitlines()[0]):
            shutil.copy2(p,s.RUN/('previous_'+name))
            original=original.replace('# DW2D 当前演示：首解排序','# DW2D 历史演示（平齐开口）：首解排序',1)
            p.write_text(header+original)
    results=(out/'RESULTS.md').read_text()
    details='新地图缝宽 0.02，为旧版的一半；开口中心逐墙为 [-0.22,0.13]、[-0.12,0.24]、[-0.23,0.12]、[-0.11,0.25]。使用固定矩形后端构建 DW 隔墙，不是随机 RR 地图。四算法使用共同地图、seed 与时间窗口。\n\n四个实际 EGL 窗口已检查并逐张审阅，地图、紫色路径、算法名字和 cost 面板符合原界面样式；FLIT B/K 规则面板正常。桌面用户验收另计。\n'
    if details not in results:(out/'RESULTS.md').write_text(results+'\n'+details)
    sources=[Path(__file__).parent/n for n in ['dw_staggered.py','dw_staggered_deliver.py','dw_staggered_finalize.py','dw_rank.py','dense_search.py','map_search.py','np_gap_verify.py','np_gap_ui.py']]
    for p in sources:shutil.copy2(p,s.RUN/'source_snapshot'/p.name)
    s.write(s.RUN/'source_manifest.json',dict(files={str(p.resolve()):s.sha(p) for p in sources}))
    manifest=s.read(out/'manifest.json')
    for p in [out/'DW2Duse.md',out/'RESULTS.md',out/'selected_paths.png',out/'final_verification.json',out/'geometry_validation.json',out/'ui_checks/verification.json',root/'DW2Duse.md']:
        manifest['artifacts'][str(p)]=s.sha(p)
    manifest.update(actual_egl_windows_reviewed=True,desktop_session_inspected=False)
    s.write(out/'manifest.json',manifest)
    s.write(s.RUN/'WORK_STATUS.json',dict(phase='complete',map='s05',seed=232006,window=.3,new_training_performed=False,ranking_all_five_passed=True,ui_all_four_reviewed=True))
    s.write(s.RUN/'delivery_complete.json',dict(complete=True,manifest=str(out/'manifest.json'),source_manifest=str(s.RUN/'source_manifest.json'),protected_file_count=len(protected),protected_files_unchanged=True,usage=str(root/'DW2Duse.md')))
    print('COMPLETE',root/'DW2Duse.md')

if __name__=='__main__':main()
