"""Read the configured timing projects via public APIs and build a local run sheet.
This module never opens an annotation task or submits a label. Only submissions with explicit first-action timestamps enter timing statistics.
"""
from loop.connector import APP, api, session, ROOT, read, O
from loop.timing import HOST
from loop.human import measure
import datetime

def build(save=True):
    conf = read(O / 'human-protocol.json')
    arms = ['纯手工计时', '预标注计时']
    names = ['纯手工', '预标注']
    tasks = []
    exported = {}
    for arm in arms:
        pid = conf[arm]['project']
        rows = api('GET', f'projects/{pid}/export?exportType=JSON&download_all_tasks=true')
        assert len(rows) == 12 and {r['data']['key'] for r in rows} == set(conf[arm]['pages']), '任务与实验清单不一致'
        exported[arm]=rows
        tasks.append({r['data']['key']: r for r in rows})
    session.get(APP + '/health', timeout=3).raise_for_status()
    result = measure(conf, exported)
    scores = [{r['key']:r for r in result[a]['rows']} for a in arms]
    cards = []
    for i, arm in enumerate(arms):
        r = result[arm]
        line = '完成 12 页后显示中位用时和漏标率'
        if r['finished'] == 12:
            value = f"{r['median_seconds']:.1f} 秒/页" if r['timed'] else '无改框页'
            line = f"中位用时 {value}（{r['timed']} 页） · 漏标率 {r['miss_rate']:.2%}"
        cards.append(f"<div><b>{names[i]}　{r['finished']} / 12</b><p>{line}</p></div>")
    if all(result[n].get('median_seconds') for n in arms):
        m, a = [result[x] for x in arms]
        dt = (m['median_seconds']-a['median_seconds'])/m['median_seconds']
        dm = m['miss_rate']-a['miss_rate']
        cards.append(f"<div><b>预标注相对纯手工</b><p>中位耗时{'减少' if dt >= 0 else '增加'} {abs(dt):.1%}，漏标率{'降低' if dm >= 0 else '升高'} {abs(dm)*100:.2f} 个百分点</p></div>")
    def link(a, j):
        c = conf[arms[a]]
        key = c['pages'][j]
        row = tasks[a][key]
        url = f"{HOST}/task/{row['id']}"
        label = f"{names[a]}　任务 {row['id']}"
        if key in scores[a]:
            secs=scores[a][key]['seconds']
            if scores[a][key].get('repeated'):label+=' · 重标'
            duration=f"{secs:.1f} 秒" if secs is not None else '无改动'
            return f'<td class="done">{label}　✓ {duration}</td>'
        if key in result[arms[a]]['conflicts']:
            return f'<td>{label}　多次计时，须核对</td>'
        if any(not r['was_cancelled'] for r in row['annotations']):
            label+=' · 重标（保留原记录）'
        return f'<td><a class="a{a}" href="{url}">{label}　↗</a></td>'
    # Counterbalance the order within 12 difficulty-matched pairs.
    lines=[]
    for i in range(12):
        a=i%2
        lines.append(f'<tr><td>第 {i+1} 对</td>{link(a,i)}{link(1-a,i)}</tr>')
    path=ROOT/'人工标注实验.html'
    content='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PaperMind · 人工标注对照实验</title>
<style>*{box-sizing:border-box}body{margin:0 auto;max-width:860px;padding:30px 20px;color:#152c34;font:16px/1.65 "PingFang SC","Microsoft Yahei",sans-serif}h1{font-size:27px;margin:6px 0}p{margin:5px 0}small{color:#536976}.cards{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}.cards div{background:#eef4f4;border-radius:10px;padding:14px;flex:1 0 280px;font-size:14px}b{font-size:16px}a{color:#135481;text-underline-offset:3px}table{width:100%;border-collapse:collapse;text-align:left;margin-top:14px}td,th{padding:9px 4px;border-bottom:1px solid #dce4e6}td a{display:block;font-weight:600}td a:hover{background:#f2f7fa}.a1,.done{color:#116658}.done{font-size:14px}section{margin-top:20px}h2{font-size:18px;margin:12px 0 4px}@media(max-width:560px){body{font-size:14px}td{font-size:13px}}</style>
<small>PaperMind　/　标注效率实验</small><h1>纯手工与预标注对照</h1>
<p>打开任务、放大、选择类别、点选框都不计时。第一次画框、移动、缩放框、换类别或删除才开始计时，点击提交结束。每对由同一个人从左到右完成。</p>
<p>纯手工从空白画框。预标注直接修改 D0 的预测结果，保留正确框，删错框、补漏框。已经在原平台提交的记录保留，可单独重标。</p>
<section><h2>统一画框规则</h2>
<p><b style="color:#15538b">题目</b>　包括题号、题干、选项、必要图表。并排的独立题目分框。单独的作答过程留给答题区。</p>
<p><b style="color:#955206">说明</b>　整组共用的标题与要求，例如“三、计算题（共 20 分）”。</p>
<p><b style="color:#116658">答题区</b>　每个独立填空、选项作答位置或解答区域分开框，可与题目重叠。无需录入文字、画文字行或批改对错。</p></section>
<h2>按顺序完成</h2>
<p>首次操作后连续计时，刷新或切换页面不会暂停。在同一浏览器返回时自动恢复进度。请使用下方入口，Label Studio 原生页面的时长单独保留。</p>
<section class="cards">'''+''.join(cards)+'''</section><small>统计时间　'''+datetime.datetime.now().strftime('%Y-%m-%d %H:%M')+'''　·　<a href="'''+HOST+'''/">刷新统计</a></small>
<table><thead><tr><th>配对</th><th>先做</th><th>再做</th></tr></thead><tbody>'''+''.join(lines)+'''</tbody></table>
<p>中位用时只统计实际改框的页面。整页核对无改动时只记完成和漏标率。未匹配参考框数除以参考框总数为漏标率，按同类、IoU 至少 0.5 一对一匹配。</p>
</html>'''
    if save:
        path.write_text(content,encoding='utf-8')
        print(path)
    return content
if __name__=='__main__':
    build()
