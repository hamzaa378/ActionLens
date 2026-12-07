"""Tiny synthetic train/reload test. No dataset download, no accuracy claim."""
from pathlib import Path
import sys,tempfile,json
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import torch
from PIL import Image,ImageDraw
from actionlens import domain_models_v420 as m
from actionlens.training_cohort_v160 import write_report,file_digest

def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td);records=[]
        for i,split in enumerate(['train','validation']):
            im=Image.new('RGB',(160,160),(10+30*i,40,60));ImageDraw.Draw(im).rectangle([40,40,110,110],fill=(200,80,20));f=p/f'im{i}.png';im.save(f);records.append({'participant':f'P{i+1}','split':split,'image':f.name,'sha256':file_digest(f),'reviewed':True,'objects':[{'label':'cup','box':[.25,.25,.6875,.6875]}]})
        s=p/'spec.json';write_report(s,{'schema':'actionlens-objects-v1','classes':['cup'],'records':records});r=m.train(s,p/'model','objects',epochs=1,authorize=True);net,meta=m.load(p/'model','objects');pred=m.predict_image(net,torch.zeros(3,160,160),meta['classes']);print(json.dumps({'status':'V420_DOMAIN_DETECTOR_SYNTHETIC_TRAIN_RELOAD_PASS_NOT_ACCURACY_VALIDATED','loss':r['loss'],'precision':r['precision'],'recall':r['recall'],'predictions':len(pred)},indent=2))
if __name__=='__main__':main()
