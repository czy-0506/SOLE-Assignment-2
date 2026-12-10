"""Render analytical figures from the independently recomputed evidence."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def make(data, target, font):
    target.mkdir(parents=True,exist_ok=True)
    def board(title, subtitle, height):
        im=Image.new('RGB',(1500,height),'white')
        draw=ImageDraw.Draw(im)
        def text(pos, value, size=25, color='#173048', anchor='la'):
            draw.text(pos,value,font=ImageFont.truetype(font,size),fill=color,anchor=anchor)
        text((29,17),title,42)
        text((30,75),subtitle,26,'#476176')
        return im,draw,text

    im,d,put=board('图 1  从 CPU 到两级归约的四个阶段','同一过滤语义，逐步改变执行平台、局部精度和归约组织',375)
    stages=[('V0  CPU','主机顺序扫全图','多线程映射'),('V1  DCU OFF','1 × 256 线程归约','局部 FP64'),
            ('早期 ON','仍是 1 × 256','局部改为 FP32'),('V2  最终 ON','最多 1024 × 256','FP64 跨组汇总')]
    for i,(title,line1,line2) in enumerate(stages):
        x=29+365*i
        fill='#EAF3F2' if i==3 else '#F1F4F9'
        d.rounded_rectangle((x,125,x+327,276),radius=13,fill=fill,outline='#9CB1C8',width=2)
        put((x+17,139),title,30)
        put((x+17,188),line1,26)
        put((x+17,225),line2,26)
        if i<3: put((x+332,188),'→',25,'#446985')
    put((30,309),'CPU 使用通用滤波器做缩放，OFF 与最终 ON 均在设备端使用 V7Vector4 映射。',26,'#476176')
    im.save(target/'01_optimization.png')

    recent=data['latest']
    im,d,put=board('图 2  三条路径的完整滤波器调用耗时','作业 1370812｜1024 × 1024 双分量｜每条路径 3 样本，条为均值',405)
    x,scale=213,209
    for k in range(6):
        z=x+k*scale
        d.line((z,122,z,320),fill='#cbd6df',width=2)
        put((z,326),str(k),24,'#476176','ma')
    for i,(name,color) in enumerate(zip(('cpu','off','on'),('#436383','#2D7794','#237C67'))):
        y=133+i*63
        put((35,y+4),name.upper(),28)
        end=x+recent['timing'][name]['mean_ms']*scale
        d.rounded_rectangle((x,y,end,y+37),radius=7,fill=color)
        put((end+15,y+3),f"{recent['timing'][name]['mean_ms']:.3f}",26)
    put((1435,326),'ms',24,'#476176','ra')
    put((30,365),'同一作业比值  CPU/OFF 1.77×     OFF/ON 9.37×     CPU/ON 16.62×',25,'#476176')
    im.save(target/'02_timing.png')

    im,d,put=board('图 3  DCU 调用内的时间差出现在哪一段','作业 1370812｜以三次正式计时均值计算',400)
    x,scale=213,372
    for k in range(7):
        z=x+k*scale/2
        d.line((z,123,z,286),fill='#cbd6df',width=2)
        put((z,293),f'{k/2:.1f}',24,'#476176','ma')
    for i,mode in enumerate(('off','on')):
        y=140+i*81
        p=recent['phases'][mode]
        a=p['timed_initial_sync_and_invalidation_ms']
        b=p['timed_update_and_sync_ms']
        c=p['timed_download_and_sync_ms']
        put((35,y+5),mode.upper(),28)
        d.rectangle((x,y,x+a*scale,y+38),fill='#a8b8c7')
        d.rectangle((x+a*scale,y,x+(a+b)*scale,y+38),fill='#2d6888')
        d.rectangle((x+(a+b)*scale,y,x+(a+b+c)*scale,y+38),fill='#237C67')
        if mode=='off':
            put((x+(a+b/2)*scale,y+4),f'{b:.3f}',25,'white','ma')
            put((x+(a+b+c/2)*scale,y+4),f'{c:.3f}',24,'white','ma')
        else:
            put((x+(a+b+c)*scale+20,y+4),f'更新 {b:.3f}   下载 {c:.3f}',25,'#173048')
    put((29,350),'蓝：更新与同步   绿：输出下载与同步   初始同步与失效约 0.001 ms',25,'#476176')
    put((1406,293),'ms',24,'#476176','ra')
    im.save(target/'03_breakdown.png')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--font',required=True)
    a=p.parse_args()
    make(json.loads(a.summary.read_text(encoding='utf-8')),a.output,a.font)
