"""Original preview: Maya's wave brightens a quiet park. No external assets."""
import json
from pathlib import Path
cast={'Maya':dict(skin=[0.88,0.63,0.43],shirt=[0.08,0.64,0.65],pants=[0.12,0.18,0.35],shoes=[0.95,0.85,0.52],hair='bun',hair_color=[0.14,0.07,0.04],height=0.95)}
def actor(**kw):return dict(who='Maya',at=[0,0],yaw=10,face='smile',**kw)
shots=[
 dict(t0=0,t1=2,text='One small wave.',set='MorningPark',cam='ws',sfx=['pop@0.2'],subject='Maya',move='creep',actors=[actor(anim='wave',talk=[0,99])]),
 dict(t0=2,t1=4,text='One big smile.',set='MorningPark',cam='mcu',subject='Maya',move='push',actors=[actor(anim='talk',talk=[0,99],faceAt=[[0.5,'grin']])]),
 dict(t0=4,t1=6,text='A brighter day.',set='MorningPark',cam='mls',sfx=['ding@0.4'],subject='Maya',move='drift',actors=[actor(anim='cheer',talk=[0,99])])]
places={'MorningPark':dict(kind='outdoor',ground='grass',backdrop='trees',props=[['bench',-8,5,15],['tree',8,6,0,{'s':1.2}],['lamp_post',-10,7,0],['flower_box',5,5,0]])}
things={'flower_box':[['block','#e4ae62',[2,0.8,0.6],[0,0,0.3]],['ball','#ff70aa',0.35,[-0.6,0,1.0]],['ball','#ffd954',0.4,[0,0,1.1]],['ball','#bb91ed',0.35,[0.6,0,1.0]]]}
spec=dict(dur=6,voice='af_heart',voice_speed=1.05,keys=['wave.','smile.','day.'],music=[[0,'playful']],cast=cast,places=places,things=things,shots=shots)
Path(__file__).with_name('timed.json').write_text(json.dumps(spec,indent=2))
print('new preview: 3 shots, 6 seconds before voice fitting')
