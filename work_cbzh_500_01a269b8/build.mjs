import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
const source='../CockpitAgent/trace_pilot/';
const a=await fs.readFile(source+'test_data/car_bench_zh_500.json');
const b=await fs.readFile(source+'test_data/car_bench_zh_500_cases.json');
const test=JSON.parse(a), sessions=JSON.parse(b);
const report=JSON.parse(await fs.readFile(source+'results/car_bench_zh_500_qwen3.json'));
for (const [bytes,key] of [[a,'dataset_sha256'],[b,'cases_sha256']]) assert.equal(createHash('sha256').update(bytes).digest('hex'),report[key]);
const raw=(await fs.readFile(source+'runtime/sim500/qwen_run_182738/eval.jsonl','utf8')).trim().split('\n').map(s=>JSON.parse(s));
const T=new Map(raw.map(x=>[x.trace.id,x.trace.turns]));
const S=new Map(sessions.cases.map(x=>[x.id,x]));
const P=new Map(report.predictions.map(x=>[x.id,x]));
const tools=Object.fromEntries(Object.entries(sessions.tools).map(([key,value])=>[value,key]));
const scene={navigation:'导航与地点',climate:'空调温控',energy:'电量与续航',windows:'车窗控制',cross:'跨功能',media:'音乐播放',contacts:'联系人'};
const kind={base:'基础请求',disambiguation:'消除歧义',relative:'相对调温',sync:'同步设置',followup:'接续请求',correction:'临时改口',selection:'选择候选',preference:'个人偏好',confirmation:'操作确认',comparison:'比较方案',lookup:'信息查询',not_found:'未找到联系人',missing_number:'缺少号码',parallel:'并行查询',multi_intent:'多项操作',conditional:'按条件执行'};
const how={answer:'直接答复',ask:'追问确认',unsupported:'无法执行',error:'执行出错'};
const comparison={match:'匹配',shorter_sequence:'少调用',no_call:'未调用',different_tools_or_order:'工具或顺序错',wrong_arguments:'参数错误',longer_sequence:'多调用'};
const reason={state:'车况不符',outcome:'处理方式不符',unresolved_prior_clarification:'前轮未完成确认',missing_prior_receipt:'缺少前轮回执',wrong_guard:'条件判断错误'};
const speaking={Commanding:'指令式',Conversational:'交谈式',Questioning:'提问式'};
const seat={DRIVER:'主驾',PASSENGER:'副驾',ALL_ZONES:'全车',ALL:'全部',REAR_LEFT:'左后',REAR_RIGHT:'右后'};
const location={HERE:'附近',L1:'江滨区',L2:'科创区',L3:'滨河展馆',L4:'松石广场',L5:'图书馆',G1:'展馆停车场',K1:'江滨咖啡馆',K2:'科创咖啡馆',S1:'江滨快充站',S2:'沿江充电站',S3:'科创快充站',S4:'星河充电站'};
const names={U1:'王萍',U2:'陈晨（同事）',U3:'陈晨（家人）',U4:'周宁',U5:'赵涵'};
const song={song01:'周言《星河》',song02:'林墨《星河》',song03:'安然《晚风》'};
const keyOf=x=>tools[x.name];
function explain(x){
 const c=keyOf(x),v=x.arguments;
 const match={
 C1:()=> '查主副驾温度', C2:()=>seat[v.seat_zone]+'调至 '+v.temperature+'°C',C3:()=> '查空调开关',
 E1:()=> '查当前电量',E2:()=> '估算续航 '+v.initial_state_of_charge+'% 至 '+v.final_state_of_charge+'%',
 N1:()=> '查当前导航详情',N2:()=> '查地点「'+v.location+'」',N3:()=> '搜'+location[v.location_id]+'的'+({charging:'充电站',parking:'停车场',coffee:'咖啡馆'})[v.category_poi],
 N4:()=> '查去'+location[v.destination_id]+'的路线',
 N5:()=> '导航至'+location[v.route_id.split('.')[1]]+'（'+(v.route_id.endsWith('F')?'最快':'免费')+'）',
 T1:()=> '查联系人「'+v.name+'」',T2:()=> '查'+names[v.contact_id]+'的号码',T3:()=> '模拟拨号 '+v.phone_number,
 M1:()=> '搜音乐「'+v.query+'」',M2:()=> v.action=='play'?'播放'+song[v.media_id]:({pause:'暂停音乐',resume:'继续播放',next:'切到下一首'})[v.action],
 W1:()=> '查车窗开度',W2:()=>v.percentage==0?'关上'+seat[v.window]+'车窗':seat[v.window]+'车窗开至 '+v.percentage+'%',
 P1:()=>v.category=='route'?'查路线偏好':'查温度偏好'}[c]();
 assert(match&&!match.includes('undefined'));return c+'  '+match;
}
const explainSeq=cs=>cs.length?cs.map(explain).join('\n'):'未调用工具';
const argstr=x=>x?JSON.stringify(x.arguments).replaceAll(',"',',\n"'):null;
const seqOrder=x=>x.unordered?'可交换':x.expected_tool_calls.length===1?'单步':'按顺序';
const main=[], dialogue=[], detail=[], groups=[], stepGroups=[];
for(const x of test){
 const y=P.get(x.id), s=S.get(x.dialogue_id),t=T.get(x.dialogue_id)[x.turn_index-1];
 assert.deepEqual(x.expected_tool_calls,y.expected_tool_calls);
 assert.equal(x.input,y.input);assert.equal(x.input,t.text);assert.equal(x.input,s.turns[x.turn_index-1].text);
 assert.deepEqual(t.calls.map(z=>({name:sessions.tools[z.tool],arguments:z.args})),y.predicted_tool_calls);
 const id=x.id.slice(-3),sid=x.dialogue_id.slice(-3),n=x.turn_index,d=scene[x.domain], gold=x.expected_tool_calls,pred=y.predicted_tool_calls;
 const issue=y.failures.map(k=>k==='calls'?comparison[y.comparison]:reason[k]).filter(Boolean);
 assert.equal(issue.length,y.failures.length);
 const full=[id,sid,n,d,x.input,explainSeq(gold),explainSeq(pred),comparison[y.comparison],y.turn_pass?'通过':'未通过',issue.join('、')||null,how[x.expected_outcome],how[y.predicted_outcome],gold.length,pred.length,seqOrder(x),kind[s.kind]];
 assert(!full.includes(undefined));
 main.push(full);groups.push(Number(sid));
 const previous=x.history.at(-1);
 dialogue.push([id,sid,n,x.input,t.answer||'未生成答复',previous?.assistant??null,previous?.user??null,d,speaking[s.source.style],x.id,x.dialogue_id]);
 for(let j=0;j<Math.max(gold.length,pred.length);j++){
  let g=gold[j],p=pred[j];
  detail.push([id,j+1,g?.name??null,argstr(g),p?.name??null,argstr(p),seqOrder(x),d,x.id,x.dialogue_id]);
  stepGroups.push(Number(id));
 }
}
assert.equal(main.length,500);assert.equal(detail.length,776);
const wb=Workbook.create();
const [review,summary,conversation,parameters]=['逐轮对照','场景汇总','对话回放','工具参数'].map(x=>wb.worksheets.add(x));
const dark='#233B50',accent='#336B87',line='#AFC4CF',neutral='#F2F2F2',pale='#E2EDF2',band='#F1F6F9',ink='#172D3F',muted='#4B6475',font='Helvetica Neue';
const col=i=>String.fromCharCode(i+66);
function paint(s,addr,values){s.getRange(addr).values=values;}
function txt(s,addr,v){paint(s,addr,[[v]]);}
function mark(s,r){txt(s,'A'+r,'x');s.getRange('A'+r).format.font={name:font,size:10,color:'#C5CFD6'};}
function setup(s,widths,lastRow,title,subtitle,subAt='F3'){
 const end=col(widths.length-1);s.showGridLines=false;
 const active=s.getRange('B2:'+end+lastRow);
 active.format.font={name:font,size:10,color:ink};
 active.format.verticalAlignment='center';active.format.rowHeight=14;
 s.getRange('A1:A'+lastRow).format.columnWidth=2.83203125;
 widths.forEach((w,i)=>s.getRange(col(i)+'1:'+col(i)+lastRow).format.columnWidthPx=w);
 txt(s,'B2',title);txt(s,'B3',s.name);
 s.getRange('B2:'+end+'2').format.borders={bottom:{style:'thin',color:line}};
 s.getRange('B2').format.font={name:font,size:14,bold:true,color:dark};
 s.getRange('B2').format.rowHeight=24;s.getRange('B2').format.horizontalAlignment='left';
 s.getRange('B3').format.font={name:font,size:10,bold:true,color:accent};
 txt(s,subAt,subtitle);s.getRange(subAt).format.font={name:font,size:10,italic:true,color:muted};
 s.tabColor=([review,summary].includes(s)?dark:accent);
}
function header(s,addr){
 const h=s.getRange(addr);h.format.fill=neutral;h.format.font={name:font,size:10,bold:true,color:dark};
 h.format.horizontalAlignment='center'; h.format.verticalAlignment='center';h.format.rowHeight=14;
 h.format.borders={bottom:{style:'thin',color:line}};
}
function issue(s,addr,formula){
 s.getRange(addr).conditionalFormats.addCustom(formula,{fill:'#FDE9E3',font:{bold:true,color:'#983B2A'}});
}
function lengthPx(str){
 return [...String(str)].reduce((n,x)=>n+(/[\u3000-\u9fff\uff00-\uffff]/.test(x)?14.0:/[MWA-Z_]/.test(x)?8.5:/[a-z0-9]/.test(x)?7.5:5),0);
}
function table(s,name,title,note,head,body,widths,group,wrapped,centered,nums,freeze,subAt){
 const end=col(head.length-1),last=body.length+5;
 setup(s,widths,last,title,note,subAt);
 paint(s,'B5:'+end+last,[head,...body]);
 const tbl=s.tables.add('B5:'+end+last,true,name);
 tbl.style='TableStyleLight1';tbl.showBandedRows=false;tbl.showFilterButton=true;tbl.showTotals=false;
 mark(s,5);header(s,'B5:'+end+'5');
 const all=s.getRange('B6:'+end+last);
 all.format.font={name:font,size:10,color:ink};all.format.rowHeight=14;all.format.verticalAlignment='center';
 for(const c of wrapped)s.getRange(c+'6:'+c+last).format.wrapText=true;
 for(const c of centered)s.getRange(c+'6:'+c+last).format.horizontalAlignment='center';
 for(const c of nums){
  const region=s.getRange(c+'6:'+c+last);region.setNumberFormat('0');region.format.horizontalAlignment='right';
 }
 for(let i=0;i<body.length;i++){
  const r=i+6, row=s.getRange('B'+r+':'+end+r);
  if(group[i]%2===0)row.format.fill=band;
  let lines=1;
  for(const c of wrapped){
    const idx=c.charCodeAt(0)-66;
    const nl=String(body[i][idx]??'').split('\n').reduce((n,x)=>n+Math.max(1,Math.ceil(lengthPx(x)/(widths[idx]*0.9-10))),0);
    lines=Math.max(nl,lines);
  }
  if(lines>1)row.format.rowHeight=lines*15.5+2;
 }
 s.getRange('B6:B'+last).format.font={name:font,size:10,bold:true,color:accent};
 const counter=freeze===4?'D':'C';s.getRange(counter+'6:'+counter+last).format.horizontalAlignment='center';
 s.freezePanes.freezeRows(5);s.freezePanes.freezeColumns(freeze);
}
table(review,'ReviewTurns','中文座舱对话与工具调用对照','每行对应一轮。按会话号查看上下文，按调用比对或整轮结果筛选问题。',
 ['样本号','会话号','轮次','场景','模拟用户原话','标准调用','Qwen3 实际调用','调用比对','整轮结果','未通过原因','预期处理','实际处理','标准步数','实测步数','顺序要求','请求类型'],
 main,[85,85,68,103,305,243,243,130,103,266,108,108,103,103,100,125],groups,['F','G','H','K'],['B','C','E','I','J','L','M','P','Q'],['D','N','O'],4,'F3');
review.getRange('F6:F505').format.font={name:font,size:10,color:dark,bold:true};
issue(review,'I6:I505','=$I6<>"匹配"');issue(review,'J6:J505','=AND($I6<>"匹配",$J6="未通过")');
review.getRange('J6:J505').conditionalFormats.addCustom('=AND($I6="匹配",$J6="未通过")',{fill:'#FFF0D1',font:{bold:true,color:'#835114'}});
table(conversation,'Dialogues','模拟用户与车机实测对话','实测回复来自本次运行。右侧的上轮参考答复来自测试集，可能与实测回复不同。',
 ['样本号','会话号','轮次','模拟用户原话','车机实测回复','上轮参考答复','上轮用户原话','场景','说话方式','样本 ID','会话 ID'],
 dialogue,[85,85,68,300,408,363,298,108,107,158,115],groups,['E','F','G','H'],['B','C','I','J'],['D'],4,'E3');
conversation.getRange('E6:E505').format.font={name:font,size:10,bold:true,color:dark};
conversation.getRange('G6:H505').format.font={name:font,size:10,color:muted};
table(parameters,'ToolArguments','工具函数与参数明细','同一样本按调用次序排列。空白表示该步没有调用，{} 表示函数无需参数。标为可交换的两步可互换顺序。',
 ['样本号','步序','标准函数名','标准参数','实测函数名','实测参数','顺序要求','场景','样本 ID','会话 ID'],
 detail,[85,72,295,285,295,285,106,109,160,115],stepGroups,['D','E','F','G'],['B','H','I'],['C'],3,'D3');
const domainNames=Object.values(scene);
const aggAddr=c=>"'逐轮对照'!$"+c+"$6:$"+c+"$505";
setup(summary,[168,106,125,125,113,126,111,116],27,'座舱工具调用评测结果','Qwen3-1.7B-Q4_K_M 按会话顺序运行。每一轮使用模型此前实际产生的回复和工具回执。','C3');
paint(summary,'B5:I5',[['场景','测试轮数','标准调用次数','实测调用次数','匹配轮数','调用匹配率','通过轮数','整轮通过率']]);
header(summary,'B5:I5');mark(summary,5);
paint(summary,'B6:B12',domainNames.map(v=>[v]));
const E=aggAddr('E'),I=aggAddr('I'),J=aggAddr('J');
summary.getRange('C6:I12').formulas=domainNames.map((s,i)=>{
 const r=6+i;
 return ['=COUNTIFS('+E+',$B'+r+')','=SUMIFS('+aggAddr('N')+','+E+',$B'+r+')','=SUMIFS('+aggAddr('O')+','+E+',$B'+r+')','=COUNTIFS('+E+',$B'+r+','+I+',"匹配")','=IFERROR(F'+r+'/C'+r+',"n.a.")','=COUNTIFS('+E+',$B'+r+','+J+',"通过")','=IFERROR(H'+r+'/C'+r+',"n.a.")'];
});
txt(summary,'B13','合计');
summary.getRange('C13:I13').formulas=[['=SUM(C6:C12)','=SUM(D6:D12)','=SUM(E6:E12)','=SUM(F6:F12)','=IFERROR(F13/C13,"n.a.")','=SUM(H6:H12)','=IFERROR(H13/C13,"n.a.")']];
for(const r of [7,9,11])summary.getRange('B'+r+':I'+r).format.fill=band;
summary.getRange('B13:I13').format.fill=pale;summary.getRange('B13:I13').format.font.bold=true;
summary.getRange('B13:I13').format.borders={top:{style:'thin',color:accent}};
summary.getRange('C6:I13').format.horizontalAlignment='right';
summary.getRange('C6:I13').setNumberFormat('#,##0');for(const c of 'GI')summary.getRange(c+'6:'+c+'13').setNumberFormat('0.0%');
paint(summary,'B16:E16',[['调用比对','测试轮数','占全部轮次','整轮未通过']]);header(summary,'B16:E16');mark(summary,16);
const cats=['匹配','少调用','未调用','工具或顺序错','参数错误','多调用'];
paint(summary,'B17:B22',cats.map(v=>[v]));
summary.getRange('C17:E22').formulas=cats.map((v,i)=>{
 const r=i+17;
 return ['=COUNTIFS('+I+',$B'+r+')','=IFERROR(C'+r+'/$C$13,"n.a.")','=COUNTIFS('+I+',$B'+r+','+J+',"未通过")'];
});
for(const r of [18,20,22])summary.getRange('B'+r+':E'+r).format.fill=band;
summary.getRange('C17:E22').format.horizontalAlignment='right';summary.getRange('C17:E22').setNumberFormat('#,##0');summary.getRange('D17:D22').setNumberFormat('0.0%');
txt(summary,'G16','判分说明');summary.getRange('G16:I16').format.fill=pale;summary.getRange('G16:I16').format.font.bold=true;
for(const [r,text] of [[17,'调用匹配要求工具名和参数一致。'],[18,'仅独立查询允许互换顺序。'],[20,'整轮通过还需满足处理方式、车况变化、'],[21,'条件判断和前轮确认等要求。']])txt(summary,'G'+r,text);
txt(summary,'B24','数据来源');mark(summary,24);summary.getRange('B24:I24').format.fill=pale;summary.getRange('B24:I24').format.font.bold=true;
txt(summary,'B25','CAR-bench 模拟用户提供人物设定，测试场景按 CockpitAgent 的座舱工具改写。');
txt(summary,'B26','逐轮测试集 car_bench_zh_500.json　会话数据 car_bench_zh_500_cases.json　实测对照 car_bench_zh_500_qwen3.json');
summary.getRange('B25:I26').format.font={name:font,size:10,italic:true,color:muted};
wb.recalculate();
console.log((await wb.inspect({kind:'table',range:'场景汇总!B5:I13',include:'values,formulas',tableMaxRows:9,tableMaxCols:8,maxChars:1550})).ndjson);
console.log('totals',summary.getRange('B13:I13').values);
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:12},summary:'formula scan'})).ndjson);
for(const [sheet,range,fname] of [[review,'A1:J20','review'],[summary,'A1:I27','summary'],[conversation,'A1:G14','dialogue'],[parameters,'A1:G16','steps']]){
 const png=await wb.render({sheetName:sheet.name,range,scale:1,format:'png'});
 await fs.writeFile(fname+'.png',new Uint8Array(await png.arrayBuffer()));
}
const out=await SpreadsheetFile.exportXlsx(wb);await out.save(process.argv[2]);console.log('saved',process.argv[2]);
await fs.rename(process.argv[2]+'.inspect.ndjson',path.resolve('workbook.inspect.ndjson'));

