"""Local desktop launcher. Processing runs in a child process; no GUI thread blocking."""
from pathlib import Path
import subprocess,sys,threading,queue,datetime,webbrowser

def launch(root):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    w=tk.Tk();w.title('ActionLens v0.46 • Video Studio');w.geometry('1100x650');w.minsize(750,520)
    frame=ttk.Frame(w,padding=18);frame.pack(fill='both',expand=True);frame.columnconfigure(1,weight=1);frame.rowconfigure(9,weight=1)
    video=tk.StringVar();base=tk.StringVar();ratio=tk.StringVar(value='15');mode=tk.StringVar(value='plan');device=tk.StringVar(value='auto');det=tk.BooleanVar(value=True);status=tk.StringVar(value='Ready');chosen={n:tk.BooleanVar(value=n=='reference') for n in ('reference','event_coverage','task_aware','adaptive','verb_task','hybrid_task')};q=queue.Queue();state={'process':None,'running':False,'output':None}
    ttk.Label(frame,text='ActionLens • Video Studio',font=('Segoe UI',20,'bold')).grid(row=0,column=0,columnspan=3,sticky='w',pady=(0,16))
    ttk.Label(frame,text='Video').grid(row=1,column=0,sticky='w');ttk.Entry(frame,textvariable=video).grid(row=1,column=1,sticky='ew');ttk.Button(frame,text='Browse',command=lambda:video.set(filedialog.askopenfilename(filetypes=[('Video','*.mp4 *.mov *.mkv'),('All files','*.*')]) or video.get())).grid(row=1,column=2)
    ttk.Label(frame,text='Mode').grid(row=2,column=0,sticky='w');ttk.Combobox(frame,textvariable=mode,values=['plan','fresh','render'],state='readonly').grid(row=2,column=1,sticky='w')
    ttk.Label(frame,text='Base job (plan) / plan job (render)').grid(row=3,column=0,sticky='w');ttk.Entry(frame,textvariable=base).grid(row=3,column=1,sticky='ew');ttk.Button(frame,text='Choose base folder',command=lambda:base.set(Path(filedialog.askdirectory(initialdir=str(root/'outputs/v400'))).name or base.get())).grid(row=3,column=2)
    ttk.Label(frame,text='Summary percent').grid(row=4,column=0,sticky='w');ttk.Spinbox(frame,from_=5,to=30,textvariable=ratio,width=8).grid(row=4,column=1,sticky='w')
    opts=ttk.Frame(frame);opts.grid(row=5,column=0,columnspan=3,sticky='w');ttk.Label(opts,text='Device').pack(side='left');ttk.Combobox(opts,textvariable=device,values=['auto','cpu','cuda'],state='readonly',width=8).pack(side='left');ttk.Checkbutton(opts,text='Detect hands and objects in fresh mode',variable=det).pack(side='left')
    ttk.Label(frame,text='Final render variants').grid(row=6,column=0,sticky='w');choices=ttk.Frame(frame);choices.grid(row=6,column=1,columnspan=2,sticky='w')
    for n,x in chosen.items():ttk.Checkbutton(choices,text=n,variable=x).pack(side='left')
    buttons=ttk.Frame(frame);buttons.grid(row=7,column=0,columnspan=3,sticky='ew',pady=12);ttk.Label(frame,textvariable=status).grid(row=8,column=0,columnspan=3,sticky='w');log=tk.Text(frame,height=15,wrap='word');log.grid(row=9,column=0,columnspan=3,sticky='nsew')
    def run():
        if state['running']:return
        try:
            f=Path(video.get()).resolve();r=float(ratio.get())/100;ps=[n for n,x in chosen.items() if x.get()];assert f.is_file() and .05<=r<=.30 and ps,'Choose a video, 5–30%, and at least one policy'
            m=mode.get();j=base.get().strip() if m=='render' else 'studio_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');b=base.get().strip();assert m=='fresh' or b,'Choose existing base or plan job name';cmd=[sys.executable,str(root/'scripts/studio_v460.py'),'--mode',m,'--video',str(f),'--job',j,'--ratio',str(r),'--policies',*ps,'--device',device.get()];cmd+=['--base-job',b] if m=='plan' else [];cmd+=[] if det.get() else ['--no-detector']
        except (ValueError,AssertionError) as e:messagebox.showerror('Input error',str(e));return
        state.update(running=True,output=None);start.configure(state='disabled');openbtn.configure(state='disabled');status.set('Processing — see log');log.delete('1.0','end')
        def worker():
            try:
                p=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1);state['process']=p
                for line in p.stdout:q.put(('line',line))
                rc=p.wait();q.put(('done',(rc,root/('outputs/v460' if m=='render' else 'outputs/v460_plans')/j/'review.html')))
            except OSError as e:q.put(('line',str(e)));q.put(('done',(2,None)))
        threading.Thread(target=worker,daemon=True).start()
    def poll():
        try:
            while True:
                k,v=q.get_nowait()
                if k=='line':log.insert('end',v);log.see('end')
                else:
                    rc,path=v;state.update(running=False,process=None,output=path if rc==0 else None);
                    if rc==0 and path.parent.parent.name=='v460_plans':base.set(path.parent.name);mode.set('render');
                    start.configure(state='normal');status.set('Complete' if rc==0 else 'Failed — inspect log');openbtn.configure(state='normal' if rc==0 else 'disabled')
        except queue.Empty:pass
        w.after(100,poll)
    def close():
        if state['running']:messagebox.showwarning('Processing','Wait for processing to finish before closing; avoids orphaning FFmpeg/model child processes.');return
        w.destroy()
    start=ttk.Button(buttons,text='Plan / Render',command=run);start.pack(side='left');openbtn=ttk.Button(buttons,text='Open comparison',state='disabled',command=lambda:webbrowser.open(state['output'].as_uri()));openbtn.pack(side='left',padx=10);w.protocol('WM_DELETE_WINDOW',close);poll();w.mainloop()
