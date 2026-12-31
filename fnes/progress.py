"""
FNES's progress bars (tqdm), in a terminal or a notebook. They never stop the work they show: without a working tqdm only a bar's message is
printed.
"""
import contextlib
import sys
import threading


class Bar:
    """ a line of text (None: none) and a tqdm bar with tqdm's arguments kw, opened by the first show() or step(); its clock also runs during a
        long step. on=False: nothing is shown """
    def __init__(self, text=None, on=True, **kw):
        self.text, self.on, self.kw, self.tqdm, self.every, self.end = text, on, kw, None, 1, threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def _open(self):
        self.on = False
        import warnings
        out = sys.stdout if 'ipykernel' in sys.modules else sys.stderr      # a notebook shows stderr as an error, on red
        if self.text:
            print(self.text, file=out)
        with warnings.catch_warnings(), contextlib.suppress(Exception):
            warnings.simplefilter('ignore')                         # tqdm in a notebook without ipywidgets: the text bar
            from tqdm.auto import tqdm
            if not (out.isatty() or 'ipykernel' in sys.modules):
                self.every = 30                                     # a line in a log file
            self.tqdm = tqdm(file=out, mininterval=0.1 if self.every == 1 else self.every, **self.kw)
            threading.Thread(target=self._clock, daemon=True).start()

    def _clock(self):
        while not self.end.wait(self.every):
            self.tqdm.refresh()

    def show(self, note, total=None):
        """ a note at the bar's end; total: the new number of steps """
        if self.on:
            self._open()
        if self.tqdm is not None and not self.end.is_set():
            if total is not None:
                self.tqdm.total = total
            self.tqdm.set_postfix_str(note, refresh=self.every == 1)

    def step(self, note=None):
        """ one step done """
        if note is not None:
            self.show(note)
        if self.tqdm is not None and not self.end.is_set():
            self.tqdm.total = max(self.tqdm.total, self.tqdm.n + 1)
            self.tqdm.update()

    def close(self):
        self.end.set()
        if self.tqdm is not None:
            self.tqdm.close()
