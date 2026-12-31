export const HEADER=['cohort','field','variant','required','word_count','example','inline_hint','strict_format','step','mobile_share','attempts','errors'];
export const FEATURES=['required','word_count','example','inline_hint','strict_format','step','mobile_share'];
export const LABELS=['Required field','Help words','Example provided','Inline hint','Strict format','Step position','Mobile share %'];
const safeId=/^[A-Za-z][A-Za-z0-9_-]{0,39}$/;
export const LIMITS={required:[0,1],word_count:[0,100],example:[0,1],inline_hint:[0,1],strict_format:[0,1],step:[1,20],mobile_share:[0,100]};
export function parseCSV(s) {
 if(typeof s!=='string'||s.length>1500000) throw Error('CSV must be under 1.5 MB.');
 s=s.replace(/^\uFEFF/,'').replace(/\r\n/g,'\n').replace(/\r/g,'\n');
 const lines=[];let row=[],cell='',quoted=false,closed=false;
 for(let i=0;i<s.length;i++){const c=s[i];
  if(quoted){if(c==='"'){if(s[i+1]==='"'){cell+='"';i++;}else{quoted=false;closed=true;}}else cell+=c;}
  else if(c==='\n'||c===','){row.push(cell.trim());cell='';closed=false;if(c==='\n'){if(row.some(x=>x!==''))lines.push(row);row=[];}}
  else if(c==='"'&&cell.trim()===''&&!closed){cell='';quoted=true;}
  else{if(closed&&c.trim()!=='')throw Error('Malformed quoted cell.');if(c==='"')throw Error('Malformed quoted cell.');cell+=c;}
 }
 if(quoted)throw Error('Unclosed quoted cell.');row.push(cell.trim());if(row.some(x=>x!==''))lines.push(row);
 if(!lines.length||lines[0].join(',')!==HEADER.join(','))throw Error('Use the exact aggregate schema in the CSV template; no extra columns.');
 if(lines.length>5001)throw Error('Use at most 5,000 aggregate rows.');
 const rows=[], seen=new Set();
 lines.slice(1).forEach((r,i)=>{const line=i+2;if(r.length!==HEADER.length)throw Error('Row '+line+': expected 12 columns.');
 const [cohort,field,variant]=r;if(!/^\d{4}-\d{2}-\d{2}$/.test(cohort)||!Number.isFinite(Date.parse(cohort))||new Date(cohort).toISOString().slice(0,10)!==cohort)throw Error('Row '+line+': use valid ISO cohort date YYYY-MM-DD.');
 if(!safeId.test(field)||!safeId.test(variant))throw Error('Row '+line+': only short anonymous field/variant codes, not names or free text.');
 const key=[cohort,field,variant].join('|');if(seen.has(key))throw Error('Row '+line+': duplicate cohort/field/variant.');seen.add(key);
 const obj={cohort,field,variant};for(let j=3;j<HEADER.length;j++){const k=HEADER[j],raw=r[j];if(!/^\d+(\.\d+)?$/.test(raw))throw Error('Row '+line+': '+k+' must be numeric.');const v=Number(raw);if(!Number.isFinite(v))throw Error('Row '+line+': nonfinite number.');if(k!=='mobile_share'&&!Number.isInteger(v))throw Error('Row '+line+': '+k+' must be integer.');
 if(k in LIMITS){const[a,b]=LIMITS[k];if(v<a||v>b)throw Error('Row '+line+': '+k+' out of range.');}obj[k]=v;}
 if(obj.attempts<25||obj.attempts>1000000||obj.errors<5||obj.attempts-obj.errors<5)throw Error('Row '+line+': privacy minimum 25 attempts and ≥5 error/non-error counts; combine or omit small groups before import.');
 rows.push(obj)});
 if(rows.length<12)throw Error('At least 12 aggregate rows are needed.');
 if(new Set(rows.map(r=>r.cohort)).size<5)throw Error('At least 5 distinct cohort dates are needed for a chronological fit/calibration/test split.');
 return rows;
}
export const sigmoid=z=>1/(1+Math.exp(-Math.max(-35,Math.min(35,z))));
export function splitChronological(rows){
 const dates=[...new Set(rows.map(r=>r.cohort))].sort();if(dates.length<5)throw Error('At least five cohort dates.');
 const nTrain=Math.max(3,Math.floor(dates.length*.6)), nCal=Math.max(1,Math.floor(dates.length*.2));
 const trainDates=dates.slice(0,nTrain),calDates=dates.slice(nTrain,nTrain+nCal),testDates=dates.slice(nTrain+nCal);
 if(!testDates.length)throw Error('No held-out cohort.');
 const groups=[trainDates,calDates,testDates].map(ds=>rows.filter(r=>ds.includes(r.cohort)));
 if(groups[0].length<8||groups[1].length<2||groups[2].length<2)throw Error('Need at least 8 training rows and 2 rows in each later partition.');
 return {train:groups[0],cal:groups[1],test:groups[2],trainDates,calDates,testDates};
}
export function fit(rows, {iterations=1100,rate=.28,l2=.008}={}){
 if(!rows.length)throw Error('Empty training set.');
 const total=rows.reduce((a,r)=>a+r.attempts,0), mean=FEATURES.map(k=>rows.reduce((a,r)=>a+r[k]*r.attempts,0)/total);
 const std=FEATURES.map((k,i)=>Math.sqrt(rows.reduce((a,r)=>a+(r[k]-mean[i])**2*r.attempts,0)/total)||1);
 const min=FEATURES.map(k=>Math.min(...rows.map(r=>r[k]))),max=FEATURES.map(k=>Math.max(...rows.map(r=>r[k])));
 const xs=rows.map(r=>[1,...FEATURES.map((k,i)=>(r[k]-mean[i])/std[i])]);
 const prior=(rows.reduce((a,r)=>a+r.errors,0)+.5)/(total+1),w=[Math.log(prior/(1-prior)),...FEATURES.map(()=>0)];
 for(let t=0;t<iterations;t++){const g=w.map(()=>0);
 rows.forEach((r,i)=>{const p=sigmoid(xs[i].reduce((a,x,j)=>a+x*w[j],0));const d=(p*r.attempts-r.errors)/total;xs[i].forEach((x,j)=>g[j]+=d*x);});
 g.forEach((x,j)=>w[j]-=rate*(x+(j?l2*w[j]:0)));}
 if(w.some(v=>!Number.isFinite(v)))throw Error('Model failed to converge.');
 return {w,mean,std,min,max,prior,iterations,l2};
}
export function predict(model,row){return sigmoid(model.w[0]+FEATURES.reduce((a,k,i)=>a+model.w[i+1]*(row[k]-model.mean[i])/model.std[i],0))}
export function factors(model,row){return FEATURES.map((k,i)=>({key:k,label:LABELS[i],effect:model.w[i+1]*(row[k]-model.mean[i])/model.std[i],coefficient:model.w[i+1],outside:row[k]<model.min[i]||row[k]>model.max[i]})).sort((a,b)=>Math.abs(b.effect)-Math.abs(a.effect))}
export function evaluate(rows,pred){
 let brier=0,loss=0,mae=0,n=0,errors=0,predSum=0;
 const scores=rows.map(r=>{const p=Math.max(1e-12,Math.min(1-1e-12,pred(r))), y=r.errors/r.attempts;n+=r.attempts;errors+=r.errors;predSum+=r.attempts*p;
 brier+=r.errors*(1-p)**2+(r.attempts-r.errors)*p*p;
 loss-=r.errors*Math.log(p)+(r.attempts-r.errors)*Math.log(1-p);mae+=r.attempts*Math.abs(y-p);return {...r,p,y};});
 return {n,errors,brier:brier/n,logloss:loss/n,mae:mae/n,observed:errors/n,predicted:predSum/n,scores};
}
export function analyze(rows){
 const split=splitChronological(rows),model=fit(split.train),cal=evaluate(split.cal,r=>predict(model,r)),test=evaluate(split.test,r=>predict(model,r)),baseline=evaluate(split.test,()=>model.prior);
 const residuals=cal.scores.map(r=>Math.abs(r.p-r.y)).sort((a,b)=>a-b);
 const envelope=residuals[Math.max(0,Math.ceil(.9*residuals.length)-1)];
 const coverage=test.scores.filter(r=>Math.abs(r.p-r.y)<=envelope+1e-12).length/test.scores.length;
 return {split,model,cal,test,baseline,envelope,coverage};
}
export function scenario(result,row){const p=predict(result.model,row);return {p,low:Math.max(0,p-result.envelope),high:Math.min(1,p+result.envelope),factors:factors(result.model,row),outside:factors(result.model,row).some(f=>f.outside)}}
export function csvText(rows){return HEADER.join(',')+'\n'+rows.map(r=>HEADER.map(k=>r[k]).join(',')).join('\n')+'\n'}
export function demoRows(seed=137){
 let state=seed>>>0;const rand=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
 const rows=[];const fields=['income_proof','course_code','guardian_contact','project_summary','date_format','consent_box'];
 for(let d=0;d<10;d++)for(let i=0;i<6;i++)for(let v=0;v<2;v++){
 const required=i===5?0:1,word_count=4+Math.floor(rand()*23),example=v===1?1:0,inline_hint=(v+i+d)%3!==0?1:0,strict_format=(i===1||i===4)?1:0,step=1+i%3,mobile_share=25+Math.floor(rand()*65),attempts=110+Math.floor(rand()*80);
 const risk=sigmoid(-1.05+.40*required+.041*(word_count-12)-.95*example-.44*inline_hint+.90*strict_format+.17*(step-2)+.014*(mobile_share-50)+(d>=8?.18:0)+(rand()-.5)*.35);
 let errors=0;for(let j=0;j<attempts;j++)if(rand()<risk)errors++;errors=Math.max(5,Math.min(attempts-5,errors));
 rows.push({cohort:new Date(Date.UTC(2026,0,5+d*7)).toISOString().slice(0,10),field:fields[i],variant:v?'example_b':'plain_a',required,word_count,example,inline_hint,strict_format,step,mobile_share,attempts,errors});}
 return rows;
}
