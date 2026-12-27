import guides from './layered-hair-guides.json' with {type:'json'};
// The single current role selector. Historical flags remain documented for
// explicit experiments, never as a competing default. Update the expected
// ordinary receipt only after independent actual-role qualification.
const flags=Object.freeze([
 '--ear-retopo','--face-balanced','--eye-sculpt','--eye-faceted','--eye-ink',
 '--ear-lobe=rim','--ear-ink-topology','--layered-hair','--fringe=observed67',
 '--fringe-flow=groom-safe','--crown-form=observed75','--fringe-taper=shifted',
 '--glint-study=satin','--cheek-fit','--jaw-fit','--neck-tone=short','--jaw-ink',
 '--front-lock-shape','--rear-return-shape'
]);
export const MANJU_CURRENT_PROFILE=Object.freeze({
 id:'manju-r85',role:'Manju fixed head-and-shoulders reference',
 headAuthoringAsset:'head-authoring-r77.json',headNode:'semantic_063_head',flags,
 expectedAssetSHA256:'2121a8fd1813666699f9509f17d73209c525271c51ff18cab6d98ec6bb475742',
 expectedAssetBytes:8419408,
 approvedAssetVariants:Object.freeze([Object.freeze({platform:'linux/arm64 Node 22.22.1',sha256:'bb2fb4fe3984f2419f7bbef62568c39b30a0d54bcc6c86a0d5d8a37462eb4de2',bytes:8419392})]),
 expectedGeometry:Object.freeze({protocol:'indexed-geometry-le-v1',meshCount:74,bytes:1400619,sha256:'86966e25921b167be33551a63b582284995fd67d930c7533af1c7ba7724f6319'}),
 actualPhysicalHairCount:73,expectedTargetMeshes:28,expectedTargetLabels:Object.freeze(['blinkHalf','blinkNear','mouthSmall','mouthWide']),expectedClips:Object.freeze(['Blink','Mouth']),
 physicalNames:Object.freeze(['closed scalp root cap',...guides.ribbons.map(q=>q.name)])
});
