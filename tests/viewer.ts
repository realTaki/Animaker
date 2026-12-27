import type { Page } from "clay/test";
import "../main";

/** Goes through every pace with the arrow key and turns the view by dragging. */
export default async function run(page: Page): Promise<void> {
    await page.step(60);
    for (let i = 0; i < 7; i++) {
        await page.screenshot({ path: `pace${i}.png` });
        await page.keyboard.press("ArrowRight");
        await page.step(97);
    }
    await page.mouse.move(400, 400); await page.mouse.down(); await page.mouse.move(700, 460, { duration: 500 }); await page.mouse.up();
    await page.screenshot({ path: "dragged.png" });
}
