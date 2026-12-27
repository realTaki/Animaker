import { task } from "clay";
import { buildBelt } from "./belt";
import { buildBoots } from "./boots";
import { Figure } from "../model/figure";
import { buildHolster } from "./holster";
import { buildPads } from "./pads";
import { Rig } from "../pose/rig";
import { Sculpt } from "../../../base/model/sculpt";
import { buildTrousers, trousersOf } from "./trousers";

/** Everything she wears from the waist down, but for the coat. */
export async function buildLegs(rig: Rig, fig: Figure, to: Sculpt): Promise<void> {
    const cloth = trousersOf(rig, fig);
    await buildTrousers(rig, fig, cloth, to);
    await task.wait();
    await buildBelt(rig, cloth, to);
    await buildHolster(rig, cloth, to);
    await buildPads(cloth, to);
    await buildBoots(rig, to);
}
