import {MathUtils, Vector3, type Camera} from 'three';
export type StudyPose={yaw:number,pitch:number,roll:number};
/** Angles of the actual CAMERA, not a clockwise rotation of an output bitmap.
 * Pilot's original fourth drawing is near 26°; its pitch/roll are calibrated,
 * not valid assumptions for unrelated illustrations or generated video. */
export function authorPose(yaw:number):StudyPose {
  if(!Number.isFinite(yaw))throw Error('Camera yaw must be finite');
  return {yaw,pitch:yaw===26?-2.3:0,roll:yaw===26?-3.5:0};
}
/** Same polar radius and local roll as preset()/capture() in the real viewer. */
export function applyStudyPose(camera:Camera,target:Vector3,pose:StudyPose,radius=5):void {
  const {yaw,pitch,roll}=pose;
  if(![yaw,pitch,roll,radius,...target.toArray()].every(Number.isFinite)||radius<=0)
    throw Error('Invalid calibrated camera pose');
  const a=MathUtils.degToRad(yaw),e=MathUtils.degToRad(pitch);
  camera.position.set(target.x+radius*Math.sin(a)*Math.cos(e),target.y+radius*Math.sin(e),target.z+radius*Math.cos(a)*Math.cos(e));
  camera.up.set(0,1,0);camera.lookAt(target);
  if(roll)camera.rotateZ(MathUtils.degToRad(roll));
  camera.updateMatrixWorld(true);
}
export function cameraReceipt(camera:Camera,width:number,height:number){
  camera.updateMatrixWorld(true);
  return {world:camera.matrixWorld.toArray(),projection:camera.projectionMatrix.toArray(),size:[width,height]};
}
