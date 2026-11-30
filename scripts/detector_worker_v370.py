"""Isolated CPU MediaPipe worker. No labels, training or network access."""
import argparse, json, subprocess, math
from pathlib import Path

def detect(media, hand_model, object_model, duration, ffmpeg):
    import mediapipe as mp
    import numpy as np
    vision=mp.tasks.vision
    base=mp.tasks.BaseOptions
    if mp.__version__!='0.10.21':raise RuntimeError('Unexpected MediaPipe version')
    w,h=640,360
    # Resized sampling grid, at approximately 1 frame/sec; source cohort is 16:9.
    cmd=[ffmpeg,'-nostdin','-v','error','-i',str(media),'-an','-vf','fps=1:start_time=0:round=up,scale=640:360','-frames:v',str(math.ceil(duration)),'-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    frames=[]
    with vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=base(model_asset_path=str(hand_model)),num_hands=2,min_hand_detection_confidence=.5,min_hand_presence_confidence=.5)) as hands, vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(base_options=base(model_asset_path=str(object_model)),score_threshold=.35,max_results=12)) as objects:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE)
        try:
            while True:
                buf=proc.stdout.read(w*h*3)
                if not buf: break
                if len(buf)!=w*h*3: raise RuntimeError('Truncated raw RGB frame')
                t=len(frames)
                if t>=duration: raise RuntimeError('Frame beyond planned duration')
                image=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.frombuffer(buf,dtype=np.uint8).reshape(h,w,3).copy())
                hr=hands.detect(image); ob=objects.detect(image)
                hs=[]
                for landmarks in hr.hand_landmarks:
                    hs.append([[round(max(0.,min(1.,p.x)),6),round(max(0.,min(1.,p.y)),6)] for p in landmarks])
                os=[]
                for d in ob.detections:
                    b=d.bounding_box;c=d.categories[0]
                    x=max(0.,min(1.,b.origin_x/w));y=max(0.,min(1.,b.origin_y/h));xx=max(0.,min(1.,(b.origin_x+b.width)/w));yy=max(0.,min(1.,(b.origin_y+b.height)/h))
                    if round(xx,6)>round(x,6) and round(yy,6)>round(y,6) and c.category_name and c.score>=.35:
                        os.append({'label':c.category_name,'score':round(float(c.score),6),'box':[round(q,6) for q in (x,y,xx,yy)]})
                frames.append({'time':t,'hands':hs,'objects':os})
                if len(frames)%100==0: print('V370 DETECTOR',len(frames),flush=True)
            if proc.wait()!=0: raise RuntimeError('FFmpeg decode failed')
        finally:
            if proc.poll() is None: proc.kill();proc.wait()
            proc.stdout.close()
    if not frames or len(frames)<math.floor(duration)-1: raise RuntimeError('Incomplete decoded frames')
    return frames

def main():
    p=argparse.ArgumentParser();p.add_argument('--media',required=True);p.add_argument('--hand',required=True);p.add_argument('--object',required=True);p.add_argument('--duration',type=float,required=True);p.add_argument('--ffmpeg',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    rows=detect(a.media,a.hand,a.object,a.duration,a.ffmpeg)
    with Path(a.output).open('x',encoding='utf-8') as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
if __name__=='__main__':main()
