"""The short manual behind Help → How to use."""

MANUAL = """
<h2>Block Annotator</h2>
<p>You see both eyes and the arena at the same moment, and mark what happens. Everything you do is
saved right away.</p>

<h3>1. Find your way</h3>
<ul>
<li><b>Click</b> the timeline to jump, <b>drag</b> to scrub. <b>Scroll</b> to zoom in on a moment,
scroll sideways to move along, and click <i>Show whole block</i> to go back.</li>
<li>Each lane shows one thing: your events, suggestions, trials and touches, lost pupil, head moves,
and the saccade rate. A lane without data is left out, and the line below the lanes says why.</li>
<li>The saccade rate is <b>uncorrected</b>: the present detector counts too many. Use it to see where
the eyes were busy, not for numbers.</li>
<li><b>N</b> and <b>P</b> go to the next and previous one in the list. <b>L</b> plays the selected one
again and again in slow motion.</li>
</ul>

<h3>2. Mark</h3>
<ul>
<li>Press the <b>number</b> of a type (1 to 9) at the right moment. <b>Events → Edit event types</b>
changes the types.</li>
<li><b>I</b> and <b>O</b> set where the selected event starts and ends. <b>T</b> and a number change
its type.</li>
<li>The moment of an event you marked is the middle between its start and end. The moment of an
accepted touch or head move was measured, so it stays where it is while it lies inside them.</li>
</ul>

<h3>3. Review suggestions</h3>
<p>A suggestion has a question mark in the list and an outline on the timeline. It is not an event
until you accept it.</p>
<table cellpadding=4>
<tr><td><b>Screen touch</b></td><td>From the arena log, with hit or miss. Suggested as Screen strike.</td></tr>
<tr><td><b>Head move after bug</b></td><td>The first head move after a bug appears. Suggested as Prey
detection. It is a guess: the animal also moves its head without a bug.</td></tr>
<tr><td><b>Pupil lost</b></td><td>The tracking found no pupil. This can be a blink or bad tracking, so
you choose the type.</td></tr>
</table>
<ul>
<li><b>A</b> accepts and goes to the next one; <b>X</b> rejects. For a lost pupil press <b>A</b> and
then the number of the type.</li>
<li>Prey capture is never suggested: mark it yourself.</li>
<li><b>Events → Suggestions</b> changes the limits, and shows at once how many suggestions they give.
What you decided stays decided.</li>
<li>To change your mind, use Undo, or choose <i>Rejected</i> above the list and accept it there.</li>
</ul>

<h3>4. The files</h3>
<ul>
<li><b>…_annotations.json</b>: your events. Event Explorer and the analysis read this one. Each event
says whether you marked it or which detector suggested it, and with which settings.</li>
<li><b>…_suggestions.json</b>: what you accepted and rejected, and what still waits.</li>
<li><b>annotator_config.yaml</b>: the types and limits of this output folder.</li>
<li>A file from before this session is first copied to <b>_superseded_&lt;time&gt;_annotator</b>.</li>
</ul>
"""
