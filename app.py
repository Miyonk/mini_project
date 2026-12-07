"""Demo website: python app.py  -> http://127.0.0.1:7860"""
import os, shutil, tempfile
import cv2
import gradio as gr
from attacks import ATTACKS
from cis import CIS, imread

cis = CIS("data/voc500")  # slow first time; features are cached after


def do_hide(text):
    if not text:
        raise gr.Error("Type a message first.")
    ids, _, repeats = cis.hide(text)
    out = tempfile.mkdtemp()
    files = []
    for i, g in enumerate(ids):  # numbered so Extract can restore the order; bytes untouched
        files.append(os.path.join(out, f"{i:03d}{os.path.splitext(cis.paths[g])[1]}"))
        shutil.copyfile(cis.paths[g], files[-1])
    return files, files, f"{len(ids)} images carry the message ({repeats} forced repeats). Nothing was modified."


def do_extract(files, attack):
    if not files:
        raise gr.Error("Upload the stego images first.")
    files = sorted(files, key=os.path.basename)  # shortcut: order comes from the 000, 001... names
    imgs = [imread(f) for f in files]
    if attack != "None":
        imgs = [ATTACKS[attack](im) for im in imgs]
    text, _, status = cis.extract(imgs)
    return [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs], f"{text}\n[{status}]"


with gr.Blocks(title="Robust Coverless Steganography") as demo:
    gr.Markdown("# Robust coverless image steganography\nHide a message by *choosing* unmodified photos, "
                "then read it back, even after the photos are attacked.")
    with gr.Tab("Hide"):
        msg = gr.Textbox(label="Secret message", value="meet at dawn")
        btn = gr.Button("Hide", variant="primary")
        info = gr.Markdown()
        gal = gr.Gallery(label="Stego images (send in this order)", columns=6)
        dl = gr.File(label="Download", file_count="multiple")
        btn.click(do_hide, msg, [gal, dl, info])
    with gr.Tab("Extract"):
        up = gr.File(label="Stego images", file_count="multiple", file_types=["image"])
        atk = gr.Dropdown(["None", *ATTACKS], value="None", label="Attack them first (to test robustness)")
        btn2 = gr.Button("Extract", variant="primary")
        out = gr.Textbox(label="Recovered message")
        seen = gr.Gallery(label="What the receiver got", columns=6)
        btn2.click(do_extract, [up, atk], [seen, out])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
