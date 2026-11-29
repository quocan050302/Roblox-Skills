"""Run in Blender after loading a compiled scene: -P inspect_scene.py -- output.json."""
import bpy,json,sys
sc=bpy.context.scene
arms=[x for x in bpy.data.objects if x.type=='ARMATURE']
if not arms:raise RuntimeError('No procedural armatures')
cam=sc.camera
if cam is None or not cam.animation_data:raise RuntimeError('No animated camera')
heads=[bpy.data.objects[a['rbx_face']] for a in arms]
samples=[];mouths=set();camera_positions=set();poses=set()
for f in range(sc.frame_start,sc.frame_end+1):
 sc.frame_set(f)
 values=tuple(round(k.value,3) for fo in heads for k in fo.data.shape_keys.key_blocks if k.name.startswith('vis_'))
 mouths.add(values);camera_positions.add(tuple(round(v,3) for v in cam.location))
 poses.add(tuple(round(v,3) for a in arms for b in a.pose.bones for v in b.rotation_quaternion))
 if f in (sc.frame_start,(sc.frame_start+sc.frame_end)//2,sc.frame_end):samples.append({'frame':f,'mouth':values,'camera':list(cam.location)})
if len(mouths)<2:raise RuntimeError('Mouth shapes never change')
if len(camera_positions)<2:raise RuntimeError('Camera never moves')
if len(poses)<2:raise RuntimeError('Skeleton pose never changes')
result={'engine':sc.render.engine,'resolution_percentage':sc.render.resolution_percentage,'base_resolution':[sc.render.resolution_x,sc.render.resolution_y],'armatures':[a.name for a in arms],'object_count':len(bpy.data.objects),'material_count':len(bpy.data.materials),'mouth_states':len(mouths),'camera_positions':len(camera_positions),'pose_states':len(poses),'samples':samples,'verified':['procedural rig','animated mouth shape keys','animated cinematic camera','changing skeleton poses']}
argv=sys.argv[sys.argv.index('--')+1:];open(argv[0],'w').write(json.dumps(result,indent=2));print(json.dumps(result))
