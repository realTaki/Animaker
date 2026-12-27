export const SKIN = 0;
/** Woven cloth: the coat, the top, the trousers. */
export const CLOTH = 1;
/** Anything hard or shiny: leather, webbing, buckles, rubber soles, the pistol. */
export const GEAR = 2;
export const HAIR = 3;
/** `open`: 0 always in shade, 0.5 as the light falls, 1 always lit. */
export function tone(kind: number, open = 0.5): number { return (kind + Math.max(0.05, Math.min(0.95, open))) / 4; }
