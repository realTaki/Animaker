// One role's authored anatomical aperture shared by the real skin opening,
// physical ocular surfaces, and true attached liner/wing. Distinct candidate
// shapes change fixed geometry, not a runtime view.
const original=Object.freeze({inner:.063,outer:.321,innerY:.349,outerY:.387,upper:.026,lower:.078,irisRy:.061,wingReach:.020,spikeReach:.001});
const faceted=Object.freeze({...original,upper:.021,lower:.084,wingReach:.032,spikeReach:.007});
export function manjuEyeProfile(style='default'){
 if(style==='default')return original;
 if(style==='faceted')return faceted;
 throw Error('Unknown Manju aperture style '+style);
}
