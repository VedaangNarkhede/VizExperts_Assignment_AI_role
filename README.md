# CAD part inspection


## How the baseline works

1. The CAD render (`FG_00.png`) shows the expected assembly. The CAD mask (`Mask_00_00.bmp`) labels the visible pixels for each part. The supplied `0000.json` maps each label to a part name.
2. The code aligns the real photo (`BG_*.png`) to the CAD view using the box outline. It checks each expected location for a matching part outline or evidence of an empty mounting hole.
3. The notebook marks supported parts in green, missing parts at their expected sites in red, and ambiguous matches in amber. It prints the missing-part JSON entries below each image pair and saves the complete report under `inspection/notebook/`.

In `TestCase2`, the two empty upper holes are flagged as `Bolts_M8_2` and `Bolts_M8_1`. Parts with zero visible pixels in the CAD mask cannot be judged from that view.

## How Gemini can help when a mask is missing

- **Real-photo mask.** The optional cells send the selected photo to Gemini and ask for outlines of visible bolt heads. The notebook fills those outlines to build and display an **observed mask**. Set `GEMINI_API` and run the optional cells to try it.
- **CAD mask.** The baseline requires this mask to know where each named part belongs. If the original CAD model is available, export a new mask with its part IDs. With only a CAD screenshot, Gemini can propose approximate part outlines. Those outlines still need to be matched to the JSON part names and checked, especially where several bolts look alike.
