"""Build the standalone review UI from the recorded run plus CPU reconstruction."""
from pathlib import Path
import json
import sys

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>座舱多智能体 · 逐轮复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f1;color:#162d36;font:16px/1.65 'Microsoft YaHei',sans-serif}
main{max-width:1150px;margin:auto;padding:28px 22px 65px}h1{font-size:clamp(26px,4vw,43px);margin:10px 0;line-height:1.3}
h2{font-size:20px;margin:22px 0 9px}small,.sub{font-size:14px;color:#49616b}header{border-top:5px solid #087668;padding-top:16px}
.box{background:white;padding:18px 22px;margin-top:16px;border:1px solid #dde5e1;border-radius:9px}
label{display:inline-block;margin:12px 20px 2px 0}select,button{font:inherit;border:1px solid #c1d0cd;background:white;color:#153843;padding:6px 12px;border-radius:5px;cursor:pointer}
button{margin:3px;padding:6px 11px}button.fail{background:#fce7d6;color:#983e20}button[aria-pressed=true]{background:#124f55;color:white;outline:2px solid #ebb443}
#tabs{margin:15px 0 5px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px;border-bottom:1px solid #dce5e0;min-width:65px}th{background:#eaf1ee;white-space:nowrap}
td:nth-last-child(-n+3){text-align:right;white-space:nowrap} .txt{min-width:210px;overflow-wrap:anywhere}.answer{min-width:100px;max-width:300px;white-space:normal!important;text-align:left!important}
a,b,.pass{color:#046e63}.warn{color:#a04018}p{margin:6px 0}.flow{display:flex;flex-wrap:wrap;gap:9px;margin:14px 0}
.flow span{background:#ecf4ef;border-left:3px solid #188979;padding:8px 12px}code{overflow-wrap:anywhere;font-family:Consolas,monospace}
.line{margin:14px 0;padding-top:12px;border-top:1px solid #dce5e0} a{margin-right:14px}
</style>
<main><header><small>北京仿真平台　/　Qwen3-1.7B　/　五组原始日志</small>
<h1>一轮请求是怎样执行的？</h1>
<p>从角色分派到模拟器写入。首屏展示第 1 段第 6 轮的三域请求，切换模式可比较同一轮。</p>
<label>模式　<select id="mode"><option>M5</option><option>M4</option><option>M3</option><option>M2</option><option>M1</option></select></label>
<label>对话　<select id="ep"><option value="1">1 · 通勤</option><option value="2">2 · 修改与撤回</option><option value="3">3 · 交替控制</option></select></label>
<div id="tabs"></div><small>橙色为原评分失败轮，深色为当前轮。选择第 2 段第 5、9 轮可追踪车窗状态的连带影响。</small></header>
<section class="box" id="body"></section>
<section class="box"><h2>同一用户轮的五种执行结果</h2><div class="scroll" id="compare"></div>
<p class="sub">M1 无缓存串行，M2 全局记忆前置，M3 全局记忆后置，M4 按需串行，M5 按需并行。M2、M3 均并行。每个模式覆盖相同脚本，但进入本轮的车况可能不同。</p></section>
<p class="sub line">选项、运行时间、命中与状态来自归档。子句、可读记忆、工具参数由现有代码和归档标签重放还原。路由和记忆提取的输出是提案，未必执行。原评分不检查聊天质量和具体导航路线。</p>
<a href="MAS_REVIEW.md">架构与补测</a><a href="mas_kv_experiment.py">原代码</a><a href="results/mas_kv_eval/ablation_details.json">原始日志</a></main>
<script>
const data=__ROWS__;
const $=i=>document.getElementById(i);
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const table=(cols,cells)=>'<table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+cells.map(t=>'<tr>'+t.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
let turn=6;
const score=x=>x?'<span class="pass">通过</span>':'<span class="warn">失败</span>';
function draw(){
 const m=$('mode').value,ep=Number($('ep').value),idx=(ep-1)*10+turn-1,t=data[m][idx];
 $('tabs').innerHTML=data[m].slice(idx-turn+1,idx-turn+11).map(z=>'<button class="'+(z.passed?'':'fail')+'" aria-pressed="'+(z.turn===turn)+'" onclick="turn='+z.turn+';draw()">第 '+z.turn+' 轮</button>').join('');
 const stage2=t.requests.slice(2).map(q=>q.role).join('、')||'无后续推理';
 const head='<small>'+m+'　/　第 '+ep+' 段　第 '+turn+' 轮　/　原评分 '+score(t.passed)+'　/　路由完全匹配 '+score(t.route_exact)+'</small><h2>'+esc(t.user)+'</h2>';
 const stages='<div class="flow"><span>① 路由与记忆　'+t.stage1_wall_ms+' ms</span><span>② '+stage2+'　'+t.stage2_wall_ms+' ms</span><span>整轮　'+t.turn_wall_ms+' ms</span></div>';
 const cells=t.requests.map(q=>[q.role,'<div class="txt">'+esc(q.clause)+'</div>',q.view?esc(JSON.stringify(q.view)):'—','<div class="answer">'+esc(q.text)+'</div>',q.input,q.cache,q.new]);
 const tools=t.tools.map(x=>'<p><code>'+esc(x.name)+' '+esc(JSON.stringify(x.args))+'</code></p>').join('')||'本轮未调用工具';
 const state=t.state;
 const info='<p>期望分支　'+t.expect_kind+'　实际分支　'+t.actual_kind+'</p><p>期望领域标签　'+esc(JSON.stringify(t.expected))+'</p><p>返回　'+esc(t.reply)+'</p><p>主驾 '+state.driver_c+' °C　风量 '+state.fan_level+' 档　灯色 '+state.ambient_color+'　车窗 '+state.driver_window+'%　导航 '+(state.navigation_active?'已启动':'未启动')+'</p>';
 $('body').innerHTML=head+stages+'<div class="scroll">'+table(['角色','收到的指令','车控记忆视图','模型提案','输入','命中','重算'],cells)+'</div><h2>实际工具调用</h2>'+tools+'<div class="line">'+info+'</div>';
 $('compare').innerHTML=table(['模式','路由','实际回复','原评分','重算','轮耗时 ms'],Object.entries(data).map(([key,ts])=>{let a=ts[idx];return [key,a.requests[0].text,'<div class="txt">'+esc(a.reply)+'</div>',score(a.passed),a.requests.reduce((n,q)=>n+q.new,0),a.turn_wall_ms]}));
}
$('mode').onchange=draw;$('ep').onchange=draw;draw();
</script></html>"""


def render(folder,out):
    report=json.loads((folder/'replay.json').read_bytes())
    source=json.loads((Path(__file__).parent/'results/mas_kv_eval/ablation_details.json').read_bytes())
    rows={}
    for name,mode in source.items():
        dst=report['arms'][name[:2]]['turns']
        for t,o in zip(dst,(turn for e in mode['episodes'] for turn in e['turns']),strict=True):
            assert t['user']==o['user']
            for k in ('reply','expect_kind','turn_wall_ms','stage1_wall_ms','stage2_wall_ms'):
                t[k]=o[k]
        rows[name[:2]]=dst
    out.write_text(PAGE.replace('__ROWS__',json.dumps(rows,ensure_ascii=False).replace('<',r'\u003c')),encoding='utf8')


if __name__=='__main__':
    render(Path(sys.argv[1]),Path(sys.argv[2]))
