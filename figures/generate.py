import csv, pathlib, html
p=pathlib.Path(__file__).resolve().parents[1]; out=p/'figures'
rows=list(csv.DictReader((p/'results/final_test/summary.csv').open()))
paired=list(csv.DictReader((p/'results/final_test/paired_contrasts.csv').open()))
def text(x,y,s,size=17,color='#243047',anchor='start',weight='normal'):
 return f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(s)}</text>'
def save(name, body):
 (out/name).write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560" viewBox="0 0 1000 560"><rect width="1000" height="560" fill="white"/>'+body+'</svg>')
b=text(45,55,'From poisoned labels to repaired models',28,weight='bold')
for i,(a,c) in enumerate([('Training data','Cats and dogs'),('Poisoning','Some cat labels → dog'),('Poisoned model','Learns incorrect labels'),('Repair','Random or cat-aware batches'),('Evaluation','Recall, accuracy, tradeoffs')]):
 x=40+i*192;b+=f'<rect x="{x}" y="180" width="165" height="110" rx="12" fill="#eaf1fa" stroke="#9bb6d9"/>'+text(x+82,220,a,16,anchor='middle',weight='bold')+text(x+82,252,c,12,anchor='middle')
 if i<4:b+=text(x+175,245,'→',23,anchor='middle')
b+=text(45,375,'Both repair methods start from the same poisoned model and use the same budget.',17)+text(45,410,'Correct labels are assumed known; repair is an adaptation of the paper’s method.',17)
save('01_project_story.svg',b)
b=text(45,50,'Class imbalance and label poisoning',28,weight='bold')+text(45,85,'Training images per class; the test set has 1,000 images per class.',16)
for j,(name,cat) in enumerate([('Balanced',500),('Imbalanced',100)]):
 x=140+j*440;b+=text(x+130,145,name,21,anchor='middle',weight='bold')
 for k,(lab,n,col) in enumerate([('Cat',cat,'#e69f55'),('Each other class',500,'#608bbd')]):
  xx=x+k*140; h=n*.45;b+=f'<rect x="{xx}" y="{410-h}" width="85" height="{h}" fill="{col}"/>'+text(xx+42,400-h,str(n),18,anchor='middle')+text(xx+42,440,lab,14,anchor='middle')
b+=text(45,510,'10% or 50% of training cats are relabeled as dogs; absolute flip counts differ.',16)
save('02_data_and_poison.svg',b)
b=text(45,50,'Cat recall: all five methods',28,weight='bold')+text(45,80,'Final test, mean across four seeds; higher means more cats recognized.',16)
methods=['poisoned','retraining','fine_tuning','random','class_aware']; colors=['#929baa','#2d806f','#c69344','#668dbb','#cf654e']; labels=['Poisoned','Retraining','Fine-tuning','Random','Class-aware']
for i,(m,c,l) in enumerate(zip(methods,colors,labels)):b+=f'<rect x="{45+i*185}" y="105" width="13" height="13" fill="{c}"/>'+text(63+i*185,117,l,13)
for j,(cond,rate) in enumerate([('balanced',10),('balanced',50),('imbalanced',10),('imbalanced',50)]):
 x=95+j*225;b+=text(x+70,455,cond.capitalize(),15,anchor='middle')+text(x+70,477,f'{rate}% flips',14,anchor='middle')
 for i,(m,c) in enumerate(zip(methods,colors)):
  row=next(r for r in rows if r['condition']==cond and int(r['flip_rate'])==rate and r['method']==m);v=float(row['cat_recall'])*100;h=v*6
  b+=f'<rect x="{x+i*28}" y="{420-h}" width="22" height="{h}" fill="{c}"/>'
for v in [0,10,20,30,40]: b+=text(70,425-v*6,str(v)+'%',12,anchor='end')+f'<line x1="75" y1="{420-v*6}" x2="970" y2="{420-v*6}" stroke="#dce2ea" stroke-width="0.7"/>'
b+=text(45,530,'Retraining and fine-tuning use different workloads from the two repair updates.',14)
save('03_cat_recall_comparison.svg',b)
b=text(45,50,'Did class-aware repair help cats?',28,weight='bold')+text(45,80,'Difference in test cat recall: class-aware minus random, in percentage points.',16)
for i,r in enumerate(paired):
 y=160+i*85;label=r['condition'].capitalize()+' · '+r['flip_rate']+'% flips';b+=text(45,y+6,label,16)
 mean=float(r['mean_cat_recall_difference'])*100; x=360+mean*140
 b+=f'<line x1="360" y1="{y}" x2="{x}" y2="{y}" stroke="#cf654e" stroke-width="7"/><circle cx="{x}" cy="{y}" r="7" fill="#cf654e"/>'+text(x+18,y+6,f'+{mean:.2f} pp',16)
 for k in range(42,46):
  v=float(r[f'seed_{k}_difference'])*100;b+=f'<circle cx="{360+v*140}" cy="{y+20}" r="3" fill="#45556d"/>'
b+=f'<line x1="360" y1="120" x2="360" y2="455" stroke="#667085"/>'+text(45,515,'Dots show individual seeds. The same test images are shared across seeds.',14)+text(45,540,'These exploratory results do not establish certified forgetting.',14)
save('04_paired_effects.svg',b)
b=text(45,50,'Cat gains can come with dog tradeoffs',28,weight='bold')+text(45,80,'Change in test recall: class-aware minus random, mean across four seeds.',16)
for j,(cond,rate) in enumerate([('balanced',10),('balanced',50),('imbalanced',10),('imbalanced',50)]):
 y=155+j*78;b+=text(45,y+5,cond.capitalize()+' · '+str(rate)+'% flips',16)
 for k,(metric,col) in enumerate([('cat_recall','#cf654e'),('dog_recall','#608bbd')]):
  a=next(r for r in rows if r['condition']==cond and int(r['flip_rate'])==rate and r['method']=='class_aware');q=next(r for r in rows if r['condition']==cond and int(r['flip_rate'])==rate and r['method']=='random'); v=(float(a[metric])-float(q[metric]))*100;xx=600+v*120
  b+=f'<line x1="600" y1="{y+k*20}" x2="{xx}" y2="{y+k*20}" stroke="{col}" stroke-width="8"/>'+text(xx+(10 if v>=0 else -10),y+k*20+5,f'{v:+.2f}',13,anchor='start' if v>=0 else 'end')
b+=f'<line x1="600" y1="120" x2="600" y2="450" stroke="#667085"/>'+text(45,510,'Orange = cat recall   Blue = dog recall   Units: percentage points',15)+text(45,535,'Different repair methods can change performance on other classes.',14)
save('05_tradeoffs.svg',b)
