# MostDynamicestEQ. I swear it's true.

It's a dynamic EQ. All the standard stuff is there. What makes it different:

* Each band has full dynamics processing, not just a simplified compressor. All of the standard
  parameters are yours for the taking.
* The dynamics processor sees a reference-level version of the band's content, not the true signal.
  This means that it's independent of the static gain adjustment on the band.
* You can chain multiple dynamics processors within a band.
* Your dynamics sidechain can be an arbitrary mix of the signal from the current band, wideband,
  other bands, external.
* There are *relative* sidechain modes: e.g. the level difference between band and wideband signal.
  There are a few caveats but it makes interesting things possible.
* Each contributor in the sidechain gets its own detector parameters: peak vs RMS, frequency
  weighting.
* There's a global post-EQ dynamics chain that lets you process the wideband signal, but you can
  still use all of the bands (and even the original pre-EQ signal) in its sidechain.

Before I explain the other fun features, I need to introduce you to the ways in which MDEQ is
designed a bit differently than most other plugins, because the design has a lot of interesting
implications.

First off, it processes mostly serially, that is, band 2 acts on the output of band 1 and so forth.
There are some exceptions for linear phase filters, see the dedicated section below.

Now for the interesting part: unlike most EQs, we don't just apply the gain changes and call it a
day. Instead, each filter produces a *difference output*: exactly what's needed to modify its input
to achieve the desired output. Then, the filter output is just added to the input.

Remember the term “difference output”, we will see that a lot in the rest of this description.
Intuitively speaking, the more a band's curve differs from the neutral straight line in the middle,
the more difference output. This means a bell or shelf filter with 0 dB gain has silent difference
output, whereas LP/HP filters pretty much always have difference output that covers the part
_removed_ by the band.

As long as you don't use any saturation, this makes no difference at all mathematically speaking,
in the end you'll get the exact same output (aside from some tiny tiny rounding differences maybe,
but we process everything with 64-bit floating point accuracy internally so this is outside the
realm of real-world concerns). Which brings us to the next topic:

## Saturation

Normally, frequency-dependent saturation requires a multiband setup with crossover filters. It can't
deal with arbitrary bells and shelves and what not. In our design, saturation depends on the
difference output. As a result:

* Saturation scales with the amount of change in the filter. In a bell/shelf that's mostly related
  to its gain; in a lowpass/highpass filter, the effect of saturation gets stronger the further we
  go beyond the cutoff. This relationship also means that a shelf/bell with 0 dB gain is not
  affected by saturation at all because there's no difference output to begin with.

* As a result, in a dynamic band, saturation will be noticeably more aggressive when the band
  applies big gain changes, _no matter if it's an up or down change_. In simple terms: the further
  away the curve is from neutral, the more saturation.

* So, you can drive saturation quite hard and it will still be subtle on filters that are subtle.

* Minimum phase filters have a wider range of effect due to phase shifts surrounding the actual
  centre frequency, so the effects of saturation will tend to be much more noticeable and broader
  than with linear phase filters. For very steep minimum phase filters there might be some
  noticeable cancellation, so in some cases you might end up having to use a linear phase filter
  which will also, as a side effect, make the area of effect of saturation more narrow.

### Pre vs post

Recall that each band processes the output of the previous band. Now, that means there is a
significant difference between pre-saturation and post-saturation:

Pre-saturation sees the band's input, i.e. the wideband signal (with any previous bands already
applied). It saturates that, and _then_ it gets filtered. Since the filter only gives difference
output, that means that the _most different_ part of the filter keeps the most saturation harmonics.

Post-saturation gets the difference output from the band and only what's in there gets saturated,
and then no more filtering happens. Usually the input for post-saturation will be at a lower level
than for pre-saturation, so in most cases you'll have to drive it harder to get the same level of
saturation.

In short: pre-saturation creates all saturation harmonics and keeps the ones near the filter's
difference output, and post-saturation creates harmonics only from the difference output, leading to
harmonics within the filter's area of effect and potentially above.

A few examples for different band types:

* Highpass pre-saturation: saturates everything but keeps only the extra harmonics below and near
  the cutoff. As a result, harmonics will be mostly confined to the removed part, and its higher
  harmonics are filtered out. This will tend to add dark-sounding saturation.
* Highpass post-saturation: saturates only the removed part of the signal. Even darker sound
  typically.
* Low shelf: similar effects as in highpass. Scales with the amount of gain change, no matter if up
  or down.
* Bell pre-saturation: saturates everything but keeps only the harmonics within the bell's area of
  effect, scaling with the amount of gain change, no matter if up or down.
* Bell post-saturation: saturates the bell's difference output, i.e. only the signal within the
  bell's area of effect. Generated harmonics may end up above the bell's range.
* Lowpass pre-saturation: saturates everything but keeps only the extra harmonics near and above the
  cutoff. This will tend to make the saturation sound gritty and dirty.
* Lowpass post-saturation: saturates mostly the removed signal, resulting in an “edgy”/“harsh”
  sound.
* High shelf: similar effects as in lowpass, no matter if you boost or cut.

### Phase cancellation issues when cutting

It's worth keeping in mind that because we're working on differences, wherever a filter reduces the
overall gain, the harmonics are phase inverted which will tend to give you an odd hollow sound that
becomes particularly noticeable while dynamics processing is doing something in the band.
This is due to the overall design and it can't be avoided. I see it as a quirk that you can embrace…
or not. Saturation tends to work well despite this if you crank it up quite a lot. For gain
increases, saturation tends to work quite well either way.

## Caveats on linear phase filters

We have these, but since they are much more expensive to compute, there are some special
optimizations:

* Linear phase filters are always applied after any minimum phase filters, no matter where in the
  list they are.
* If all linear phase filters are static (no dynamics and no saturation), they are all computed in
  one go.
* If some linear phase filters have active dynamics processing, these are done individually after
  the combined static ones.
* If at least one linear phase filter uses saturation, all linear phase filters are computed
  separately, in order.

The biggest reason we try to avoid computing all linear phase filters in sequence is that each layer
of linear phase filtering adds extra latency. If you were to use 10 linear phase filters and force
them to run in serial, you get ten times the latency of a single filter.

Consequently, the best way to avoid a lot of overhead is to use linear phase filters as sparingly as
possible, and ideally only for static adjustments. If you do need dynamics processing on linear
phase filters, do it on as few of them as possible. If you do need saturation on a linear phase
filter, keep the overall number of linear phase filters as low as possible.
