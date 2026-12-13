"""Fine-tune Sentence-BERT on verbose question/reference-table triplets."""
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--data', default=str(HERE/'data/prepared.json'))
parser.add_argument('--output', default=str(HERE/'model'))
parser.add_argument('--base', default='sentence-transformers/all-MiniLM-L6-v2')
parser.add_argument('--max-questions',type=int,default=3000)
parser.add_argument('--batch-size',type=int,default=16)
parser.add_argument('--epochs',type=int,default=1)
parser.add_argument('--seed',type=int,default=42)
args=parser.parse_args()
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
randomizer=random.Random(args.seed)
groups=[x for x in json.loads(Path(args.data).read_text()) if x['split']=='train']
samples=[]
for group in groups:
    tables=group['tables']
    for q in group['questions']:
        negatives=sorted(set(tables)-set(q['gold_tables']))
        if not negatives: continue
        positive=randomizer.choice(q['gold_tables'])
        negative=randomizer.choice(negatives)
        def text(n): return n+': '+', '.join(tables[n])
        samples.append({'question_id':q['question_id'],'schema_id':group['schema_id'],
            'question':q['questions']['verbose'],'positive':text(positive),'negative':text(negative)})
randomizer.shuffle(samples)
samples=samples[:args.max_questions]
if len(samples)<2: raise RuntimeError('Not enough training triplets')
output=Path(args.output)
if output.exists() and any(output.iterdir()): raise RuntimeError(f'Output is not empty: {output}')
model=SentenceTransformer(args.base)
model.max_seq_length=256
model.train()
device=model.device
optim=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0.01)
losses=[]; started=time.perf_counter()
for epoch in range(args.epochs):
    randomizer.shuffle(samples)
    for start in range(0,len(samples),args.batch_size):
        batch=samples[start:start+args.batch_size]
        features=model.tokenize([r[k] for k in ('question','positive','negative') for r in batch])
        features={k:(v.to(device) if hasattr(v, 'to') else v) for k,v in features.items()}
        embeddings=F.normalize(model(features)['sentence_embedding'],p=2,dim=1)
        q,p,n=embeddings.split(len(batch))
        logits=torch.stack(((q*p).sum(dim=1),(q*n).sum(dim=1)),dim=1)/0.07
        loss=F.cross_entropy(logits,torch.zeros(len(batch),dtype=torch.long,device=device))
        optim.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optim.step()
        losses.append(float(loss.detach().cpu()))
        if len(losses)%25==0: print(f'epoch {epoch+1} step {len(losses)} loss {losses[-1]:.4f} elapsed {time.perf_counter()-started:.1f}s',flush=True)
model.save(str(output))
metadata={'base_model':args.base,'task':'question-to-reference-table retrieval','source_split':'official train only',
    'training_question_variant':'verbose','seed':args.seed,'epochs':args.epochs,'batch_size':args.batch_size,
    'learning_rate':2e-5,'temperature':0.07,'objective':'per-question positive versus one random same-schema non-reference table',
    'sampled_questions':len(samples),'sampled_schema_count':len({r['schema_id'] for r in samples}),
    'steps':len(losses),'mean_training_loss':sum(losses)/len(losses),'seconds':time.perf_counter()-started,
    'device':str(device),'limitations':'SQL table labels and automatically sampled negatives may be incomplete or semantically valid alternatives.'}
(output/'training_metadata.json').write_text(json.dumps(metadata,indent=2))
(HERE/'data/train_question_ids.json').write_text(json.dumps(sorted(r['question_id'] for r in samples)))
print(json.dumps(metadata,indent=2),flush=True)
