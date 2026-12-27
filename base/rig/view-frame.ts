import {Object3D,Quaternion,Vector3} from "three";
export type DrawingFrame={metresPerUnit:number,centre:Vector3,axes:Quaternion};
export function makeHeadView(head:Object3D,root:Object3D,frame:DrawingFrame){
 if(!(frame.metresPerUnit>0))throw Error("Invalid drawing unit");
 root.updateMatrixWorld(true);
 const rest=head.getWorldQuaternion(new Quaternion()).invert().multiply(root.getWorldQuaternion(new Quaternion())).multiply(frame.axes);
 const turn=new Quaternion(),inverse=new Quaternion(),place=new Vector3(),local=new Vector3(),origin=new Vector3(),ahead=new Vector3(),across=new Vector3();
 return {origin,local,ahead,across,update(camera:Object3D){
  head.localToWorld(origin.copy(frame.centre)); camera.getWorldPosition(local).sub(origin).normalize();
  head.getWorldQuaternion(turn).multiply(rest);local.applyQuaternion(inverse.copy(turn).invert());
  const unit=frame.metresPerUnit*head.getWorldScale(place).x;
  across.set(unit,0,0).applyQuaternion(turn);ahead.set(0,0,unit).applyQuaternion(turn);
  return Math.atan2(local.x,local.z)*180/Math.PI;
 }};
}
