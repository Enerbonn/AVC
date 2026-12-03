# AVC — Audio Visual Context

Turn recordings into context an AI can follow: timestamped speech, visual pages,
OCR and a source guide. AVC extracts source material rather than summarizing it.

## Get started

Windows, Python 3.12 recommended. Install FFmpeg (including ffprobe) on PATH.
Run **Setup AVC.cmd** once, then **Start AVC.cmd**. Run Setup again to repair
an installation; your recordings and exports are preserved.

1. **Add recordings.** Paste paths or browse for one or several files.
2. **Choose setup.** Use defaults immediately, review one short clip and apply its
   settings to the batch, or review each recording separately.
3. **Choose outputs.** SRT speech, visual PDF, structured OCR, separate audio, or a
   combination. Create a Kaggle or Colab notebook, upload your recordings, and run
   both code cells. Import `learning-results.zip` into the matching AVC job.

Local preview lets you check a short clip, crop and frame selection before cloud
processing. The local editor also supports visual exports. Cloud speech can use
CUDA; visual selection and OCR run on the cloud CPU. Upload and account sign-in
remain manual. See the [cloud guide](docs/CLOUD-LEARNING.md) and
[preview guide](docs/MANUAL.md).

## Defaults and results

Automatic crop compares suggestions at 5, 10 and 30 seconds for each recording.
It keeps the full frame if they disagree or cannot be verified. Short recordings
use proportional sample times. Defaults favor completed views, summarize movement,
and scan every 0.5 seconds. A visual export limit of 0 means unlimited.

Each recording gets its own output folder and `SOURCES.md`. Match SRT cue times
with visual timestamps; OCR JSON includes text, confidence and regions. Shared
crops scale with resolution and work best with matching layouts. A local preview
range does not trim the full cloud recording.

Speech, equations, Taglish and frame selection can contain mistakes or omissions.
Check important passages against the recording. Opening crop samples cannot prove
that the layout stays the same throughout. Cloud quotas and availability vary;
no automatic upload, live cloud polling or cross-session recovery is included.
The current cloud runtime still needs a live end-to-end provider check.

## Use the context with AI

- [Watch skill](https://github.com/Enerbonn/watch): give it the SRT, timestamped
  visual PDFs and `SOURCES.md` to explore the recording and ask follow-up questions.
- [review(er) skill](https://github.com/Enerbonn/review-er): use the same resources
  for guided study, practice questions and exam reviewers.
- [TransVision](https://github.com/Enerbonn/TransVision): AVC's predecessor and
  the source of its visual extraction engine; a standalone visual review tool.

## Credits and license

Created by Irvin John J. Parulan. Visual processing builds on TransVision and
[FrameRead](https://github.com/pr1hm/FrameRead). Speech uses faster-whisper and
Whisper models. See [LICENSE](LICENSE), [NOTICE](NOTICE) and the included model
license. AVC is an independent project.
