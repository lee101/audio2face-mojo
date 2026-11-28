# Debug tool: wav -> log-mel [1, 64, T] written as an MTW1 tensor file.
from std.sys import argv
from tensor import Tensor, shp
from tensor_io import write_tensors
from audio.wav import Wav
from audio.mel import LogMel, NMELS, num_frames


def main() raises:
    var args = argv()
    var wav = Wav(String(args[1]))
    var mel = LogMel()
    var T = num_frames(wav.n)
    var x = Tensor(shp(1, NMELS, T))
    mel.compute_ncl(wav.samples, wav.n, x.data)
    _ = wav^  # keep the samples alive until the raw-pointer read is done
    var outs = List[Tensor]()
    outs.append(x^)
    write_tensors(String(args[2]), outs)
