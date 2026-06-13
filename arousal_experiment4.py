from psychopy import prefs
prefs.hardware['audioLib'] = ['PTB']
prefs.hardware['audioLatencyMode'] = '3'

from psychopy import visual, core, event, gui, data, logging, sound
from psychopy.hardware import keyboard
import os
import csv
import random
import pandas as pd
from datetime import datetime

# CONFIGURATION

CONFIG = {
    'screen_size': [1920, 1080],
    'fullscreen': True,
    'background_color': [0, 0, 0],
    'text_color': [1, 1, 1],

    # Trial timing
    'fixation_duration': 1.0,
    'washout_min': 8.0,
    'washout_max': 8.0,
    

    # Clip durations
    'gtzan_clip_duration': 30.0,    # Full 30-second GTZAN clips

    # Fade in/out duration (seconds) applied to each audio clip
    'audio_fade_duration': 1.0,

    # 2D Affect Grid configuration
    'grid_size': 1.0,               # grid extends from -0.5 to +0.5 in norm units
    'grid_pos': [0, 0],             # centered
    'grid_color': [0.4, 0.4, 0.4],  # grid lines
    'cursor_color': [1, 1, 0],      # bright yellow cursor
    'cursor_size': 0.025,
    'reset_cursor_each_trial': True,

    # Rating range - cursor coordinates map to this
    'rating_range': (-1.0, 1.0),
}

# PARTICIPANT INFO DIALOG

def get_participant_info():
    exp_info = {
        'participant_id': '',
        'age': '',
        'gender': ['', 'female', 'male', 'non-binary', 'prefer not to say'],
        'hearing_normal': ['yes', 'no'],
    }
    dlg = gui.DlgFromDict(
        dictionary=exp_info,
        title='Auditory Affect Experiment',
        order=['participant_id', 'age', 'gender', 'hearing_normal']
    )
    if not dlg.OK:
        core.quit()
    exp_info['date'] = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    return exp_info



# BLOCK ASSIGNMENT
# 48 GTZAN clips total (from stimuli.csv), split into 2 blocks of 24.
# Trial order within each block is randomized per participant.

def split_gtzan_blocks(stim_df, pid):
    """Shuffle all GTZAN clips and split into two balanced blocks of 24."""
    gtzan_df = stim_df[stim_df['stim_source'] == 'gtzan'].copy()
    try:
        seed = int(''.join(filter(str.isdigit, str(pid))) or '42')
    except Exception:
        seed = 42
    gtzan_df = gtzan_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    block1 = gtzan_df.iloc[:24].reset_index(drop=True)
    block2 = gtzan_df.iloc[24:48].reset_index(drop=True)
    return block1, block2



# STIMULUS LOADING
def load_stimuli(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"stimuli.csv not found at {csv_path}.")
    df = pd.read_csv(csv_path)
    required_cols = ['stim_id', 'stim_source', 'file_path']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"stimuli.csv missing required column: {col}")
    return df


def get_block_trials(stim_df, source, randomize=True, seed=None):
    block_df = stim_df[stim_df['stim_source'] == source].copy()
    if randomize:
        block_df = block_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return block_df



# 2D AFFECT GRID - visual components and coordinate mapping
def build_affect_grid(win):
    # Build the 2D affect grid visualization.
    # Returns a dict of visual components and the grid bounds for coordinate mapping.
    grid_half = CONFIG['grid_size'] / 2  
    gx, gy = CONFIG['grid_pos']
    
    # Outer box
    grid_box = visual.Rect(
        win, width=CONFIG['grid_size'], height=CONFIG['grid_size'],
        pos=CONFIG['grid_pos'],
        lineColor=[1, 1, 1], lineWidth=4,
        fillColor=None,
    )
    
    # Crosshair through middle
    h_line = visual.Line(
        win, start=(gx - grid_half, gy), end=(gx + grid_half, gy),
        lineColor=[0.55, 0.55, 0.55], lineWidth=2
    )
    v_line = visual.Line(
        win, start=(gx, gy - grid_half), end=(gx, gy + grid_half),
        lineColor=[0.55, 0.55, 0.55], lineWidth=2
    )
    
    # Axis labels: X = Valence, Y = Arousal
    label_offset = 0.07
    label_height = 0.057   
    bold = True

    # X-axis (horizontal): Valence - Unpleasant (left) to Pleasant (right)
    sad_label = visual.TextStim(
        win, text='Unpleasant',
        pos=[gx - grid_half - label_offset, gy],
        color=[1, 0.45, 0.45],   # soft red
        height=label_height, bold=bold,
        alignText='right', anchorHoriz='right'
    )
    happy_label = visual.TextStim(
        win, text='Pleasant',
        pos=[gx + grid_half + label_offset, gy],
        color=[0.45, 1, 0.55],   # soft green
        height=label_height, bold=bold,
        alignText='left', anchorHoriz='left'
    )

    # Y-axis (vertical): Arousal - Low (bottom) to High (top)
    sleepy_label = visual.TextStim(
        win, text='Low Arousal',
        pos=[gx, gy - grid_half - label_offset],
        color=[0.6, 0.8, 1],     # soft blue
        height=label_height, bold=bold,
        alignText='center', anchorVert='top'
    )
    aroused_label = visual.TextStim(
        win, text='High Arousal',
        pos=[gx, gy + grid_half + label_offset],
        color=[1, 0.85, 0.3],    # soft amber
        height=label_height, bold=bold,
        alignText='center', anchorVert='bottom'
    )


    # Empty placeholder stims
    q_height = 0.001
    q1 = visual.TextStim(win, text='', pos=[0, 0], height=q_height)
    q2 = visual.TextStim(win, text='', pos=[0, 0], height=q_height)
    q3 = visual.TextStim(win, text='', pos=[0, 0], height=q_height)
    q4 = visual.TextStim(win, text='', pos=[0, 0], height=q_height)

    # Hidden placeholder stims so draw_grid() doesn't need changing
    arousal_label = visual.TextStim(win, text='', pos=[0, 0], height=0.001)
    valence_label = visual.TextStim(win, text='', pos=[0, 0], height=0.001)

    # The cursor
    cursor = visual.Circle(
        win, radius=CONFIG['cursor_size'] * 1.3,
        pos=CONFIG['grid_pos'],
        fillColor=CONFIG['cursor_color'],
        lineColor=[1, 1, 1],
        lineWidth=1.5,
    )

    # Trail dots
    trail_dots = []

    # Coordinate readout 
    coord_display = visual.TextStim(
        win, text='Valence: 0.00  |  Arousal: 0.00',
        pos=[gx, gy - grid_half - 0.21],
        color=[1, 1, 0.6], height=0.05, bold=True,
        alignText='center'
    )

    components = {
        'grid_box': grid_box,
        'h_line': h_line,
        'v_line': v_line,
        'arousal_label': arousal_label,
        'sleepy_label': sleepy_label,
        'aroused_label': aroused_label,
        'valence_label': valence_label,
        'sad_label': sad_label,
        'happy_label': happy_label,
        'q1': q1, 'q2': q2, 'q3': q3, 'q4': q4,
        'cursor': cursor,
        'trail_dots': trail_dots,
        'coord_display': coord_display,
        'grid_bounds': (gx - grid_half, gx + grid_half, gy - grid_half, gy + grid_half),
    }
    return components


def draw_grid(grid_components):
    # Draw all grid elements 
    grid_components['grid_box'].draw()
    grid_components['h_line'].draw()
    grid_components['v_line'].draw()
    grid_components['arousal_label'].draw()
    grid_components['valence_label'].draw()
    grid_components['sleepy_label'].draw()
    grid_components['aroused_label'].draw()
    grid_components['sad_label'].draw()
    grid_components['happy_label'].draw()
    grid_components['q1'].draw()
    grid_components['q2'].draw()
    grid_components['q3'].draw()
    grid_components['q4'].draw()
    for dot in grid_components['trail_dots']:
        dot.draw()
    grid_components['cursor'].draw()
    grid_components['coord_display'].draw()


def screen_to_rating(screen_x, screen_y, grid_components):
    # Convert screen coordinates to (valence, arousal) rating in [-1, 1]
    # X-axis = Valence (left = Unpleasant, right = Pleasant)
    # Y-axis = Arousal (bottom = Low, top = High)
    x_min, x_max, y_min, y_max = grid_components['grid_bounds']
    
    # Clamp screen position to grid bounds
    clamped_x = max(x_min, min(x_max, screen_x))
    clamped_y = max(y_min, min(y_max, screen_y))
    
    # Normalize to [-1, 1]
    valence = ((clamped_x - x_min) / (x_max - x_min)) * 2 - 1
    arousal = ((clamped_y - y_min) / (y_max - y_min)) * 2 - 1
    
    return valence, arousal, clamped_x, clamped_y

# TRIAL FUNCTION
def run_trial(win, trial_info, components, grid_components, exp_info,
              trial_num, block_label, continuous_writer, summary_writer,
              kb, mouse):
    
    # Run a single trial with 2D affect grid rating.
    
    fixation = components['fixation']
    instruction = components['instruction']
    washout_text = components['washout_text']
    global_clock = components['global_clock']
    cursor = grid_components['cursor']
    
    # 1. FIXATION
    fixation.draw()
    win.flip()
    core.wait(CONFIG['fixation_duration'])
    
    if 'escape' in kb.getKeys(['escape']):
        return 'quit'
    
    # 2. AUDIO PLAYBACK + 2D RATING
    audio_path = trial_info['file_path']
    try:
        clip = sound.Sound(audio_path, stereo=True, hamming=False)
    except Exception as e:
        logging.error(f"Could not load audio: {audio_path} - {e}")
        return 'error'
    
    if trial_info['stim_source'] == 'gtzan':
        max_duration = CONFIG['gtzan_clip_duration'] or clip.getDuration()
    else:
        max_duration = clip.getDuration()
    
    fade_dur = CONFIG['audio_fade_duration']

    # Reset cursor to center
    if CONFIG['reset_cursor_each_trial']:
        cursor.pos = CONFIG['grid_pos']
        mouse.setPos(CONFIG['grid_pos'])
    
    # Clear any previous trail
    grid_components['trail_dots'] = []
    
    # Start audio + clock
    trial_clock = core.Clock()
    clip.volume = 0.0          # start silent for fade-in
    clip.play()
    trial_clock.reset()
    
    frame_count = 0
    last_trail_time = 0.0
    
    while trial_clock.getTime() < max_duration:
        current_t = trial_clock.getTime()

        # Fade in / fade out 
        time_remaining = max_duration - current_t
        if current_t < fade_dur:
            clip.volume = current_t / fade_dur
        elif time_remaining < fade_dur:
            clip.volume = time_remaining / fade_dur
        else:
            clip.volume = 1.0
        
        # Get mouse position
        mouse_x, mouse_y = mouse.getPos()
        valence, arousal, clamped_x, clamped_y = screen_to_rating(
            mouse_x, mouse_y, grid_components
        )
        
        # Update cursor position (clamped to grid)
        cursor.pos = (clamped_x, clamped_y)

        # Update coordinate readout
        grid_components['coord_display'].text = (
            f'Valence: {valence:+.2f}  |  Arousal: {arousal:+.2f}'
        )
        
        # Add trail dot every 0.5s 
        if current_t - last_trail_time > 0.5:
            trail = visual.Circle(
                win, radius=CONFIG['cursor_size'] * 0.4,
                pos=(clamped_x, clamped_y),
                fillColor=[0.6, 0.6, 0.0],  # faded yellow
                lineColor=None,
                opacity=0.3
            )
            grid_components['trail_dots'].append(trail)
            # Cap trail length to avoid clutter
            if len(grid_components['trail_dots']) > 20:
                grid_components['trail_dots'].pop(0)
            last_trail_time = current_t
        
        # Draw everything
        instruction.draw()
        draw_grid(grid_components)
        win.flip()
        
        # Log
        continuous_writer.writerow({
            'participant_id': exp_info['participant_id'],
            'block': block_label,
            'trial_num': trial_num,
            'stim_id': trial_info['stim_id'],
            'stim_source': trial_info['stim_source'],
            'frame': frame_count,
            'audio_time': round(current_t, 4),
            'global_time': round(global_clock.getTime(), 4),
            'arousal': round(arousal, 4),
            'valence': round(valence, 4),
            'cursor_x': round(clamped_x, 4),
            'cursor_y': round(clamped_y, 4),
        })
        frame_count += 1
        
        if 'escape' in kb.getKeys(['escape']):
            clip.stop()
            return 'quit'
    
    clip.stop()
    end_arousal = arousal
    end_valence = valence
    
    # 3. POST-AUDIO OVERALL EMOTION RATING
    # Participant places cursor where their overall felt emotion sits,
    # then LEFT-CLICKS to confirm. No time limit.
    cursor.pos = CONFIG['grid_pos']
    mouse.setPos(CONFIG['grid_pos'])
    grid_components['trail_dots'] = []

    # Turn the grid box red for the evaluation screen
    grid_components['grid_box'].lineColor = [1, -1, -1]
    grid_components['grid_box'].lineWidth = 5

    # Post-audio instruction text
    post_instruction = visual.TextStim(
        win,
        text=('Overall, how did that sound make you feel?\n'
              'Place the cursor where your OVERALL emotion sits,\n'
              'then LEFT-CLICK to confirm.'),
        color=CONFIG['text_color'], height=0.05,
        pos=[0, 0.85], wrapWidth=1.6
    )
    
    # Visual feedback for confirmation
    confirmation_text = visual.TextStim(
        win, text='Recorded', color=[0, 1, 0],
        height=0.045, pos=[0, -0.85]
    )

    mouse.clickReset()
    post_arousal = 0.0
    post_valence = 0.0
    has_moved = False
    confirmed = False
    
    while not confirmed:
        # Get cursor position
        mouse_x, mouse_y = mouse.getPos()
        p_valence, p_arousal, clamped_x, clamped_y = screen_to_rating(
            mouse_x, mouse_y, grid_components
        )
        cursor.pos = (clamped_x, clamped_y)
        post_arousal = p_arousal
        post_valence = p_valence

        # Update coordinate readout
        grid_components['coord_display'].text = (
            f'Valence: {p_valence:+.2f}  |  Arousal: {p_arousal:+.2f}'
        )
        
        # Track whether the participant has actually moved the cursor
        if abs(mouse_x - CONFIG['grid_pos'][0]) > 0.005 or abs(mouse_y - CONFIG['grid_pos'][1]) > 0.005:
            has_moved = True
        
        # Draw
        post_instruction.draw()
        draw_grid(grid_components)
        win.flip()
        
        # Check for left-click confirmation (only if cursor has moved off center)
        if has_moved:
            buttons, _ = mouse.getPressed(getTime=True)
            if buttons[0]:   # left button
                confirmed = True

        if 'escape' in kb.getKeys(['escape']):
            return 'quit'
    
    # Brief green checkmark confirmation (200ms)
    for _ in range(12):
        post_instruction.draw()
        draw_grid(grid_components)
        confirmation_text.draw()
        win.flip()
    
    # Restore grid box to normal white for next trial
    grid_components['grid_box'].lineColor = [1, 1, 1]
    grid_components['grid_box'].lineWidth = 4
    
    # 4. WRITE TRIAL SUMMARY
    summary_writer.writerow({
        'participant_id': exp_info['participant_id'],
        'block': block_label,
        'trial_num': trial_num,
        'stim_id': trial_info['stim_id'],
        'stim_source': trial_info['stim_source'],
        'file_path': trial_info['file_path'],
        'clip_duration': round(max_duration, 3),
        'end_arousal': round(end_arousal, 4),
        'end_valence': round(end_valence, 4),
        'overall_arousal': round(post_arousal, 4),
        'overall_valence': round(post_valence, 4),
        'trial_start_global': round(global_clock.getTime() - max_duration, 4),
    })
    
    # 5. WASHOUT - countdown from 8 to 0
    washout_duration = random.uniform(CONFIG['washout_min'], CONFIG['washout_max'])
    washout_clock = core.Clock()
    countdown_text = visual.TextStim(
        win, text='', color=[0.7, 0.7, 0.7], height=0.4, bold=True,
        pos=[0, -0.25]
    )
    while washout_clock.getTime() < washout_duration:
        elapsed = washout_clock.getTime()
        remaining = int(washout_duration - elapsed)
        washout_text.draw()
        countdown_text.text = str(remaining)
        countdown_text.draw()
        win.flip()
        if 'escape' in kb.getKeys(['escape']):
            return 'quit'
    
    return 'ok'

# INSTRUCTION SCREENS
def show_instructions(win, text, kb, wait_for_key=True):
    instr = visual.TextStim(
        win, text=text, color=CONFIG['text_color'],
        height=0.060, wrapWidth=1.85, alignText='center', bold=True
    )
    instr.draw()
    win.flip()
    if wait_for_key:
        event.clearEvents()
        keys = event.waitKeys(keyList=['space', 'escape'])
        if 'escape' in keys:
            core.quit()


# PRACTICE PHASE
def run_practice(win, components, grid_components, exp_info, kb, mouse,
                 practice_stimuli):
    show_instructions(win,
        "PRACTICE PHASE  (4 clips)\n\n"
        "You will rate each music clip on a 2D grid.\n\n"
        " X-axis (Valence): Unpleasant  to  Pleasant\n"
        " Y-axis (Arousal): Low  to  High\n\n"
        "Move the YELLOW DOT with your mouse while listening.\n"
        "Your current Valence and Arousal values are shown below the grid.\n\n"
        "After each clip, the grid turns RED:\n"
        "Place the cursor at your OVERALL emotional response,\n"
        "then LEFT-CLICK to confirm.\n\n"
        "Press SPACE to begin practice.",
        kb
    )
    
    import io
    null_continuous = csv.DictWriter(io.StringIO(), fieldnames=[
        'participant_id','block', 'trial_num', 'stim_id',
        'stim_source', 'frame', 'audio_time', 'global_time',
        'arousal', 'valence', 'cursor_x', 'cursor_y'
    ])
    null_summary = csv.DictWriter(io.StringIO(), fieldnames=[
        'participant_id','block', 'trial_num', 'stim_id',
        'stim_source', 'file_path',
        'clip_duration', 'end_arousal', 'end_valence',
        'overall_arousal', 'overall_valence', 'trial_start_global'
    ])
    
    for i, trial in practice_stimuli.iterrows():
        run_trial(
            win, trial, components, grid_components, exp_info,
            trial_num=i+1, block_label='practice',
            continuous_writer=null_continuous,
            summary_writer=null_summary,
            kb=kb, mouse=mouse
        )
    
    show_instructions(win,
        "Practice complete!\n\n"
        "The real experiment will now begin.\n"
        "Rate each clip continuously on the 2D grid,\n"
        "then LEFT-CLICK to confirm your overall rating.\n\n"
        "Press SPACE to start.",
        kb
    )

# MAIN EXPERIMENT
def main():
    exp_info = get_participant_info()
    pid = exp_info['participant_id']
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    stim_csv = os.path.join(script_dir, 'stimuli.csv')
    data_dir = os.path.join(script_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    continuous_file = os.path.join(
        data_dir, f"sub-{pid}_continuous_{exp_info['date']}.csv"
    )
    summary_file = os.path.join(
        data_dir, f"sub-{pid}_summary_{exp_info['date']}.csv"
    )
    
    stim_df = load_stimuli(stim_csv)
    practice_df = stim_df[stim_df['stim_source'] == 'practice'].head(4).copy()
    
    block1_trials, block2_trials = split_gtzan_blocks(stim_df, pid)
    blocks = [
        ('block1_gtzan', block1_trials),
        ('block2_gtzan', block2_trials),
    ]
    
    BREAK_EVERY = 6   # participant gets a rest break every N clips within a block
    
    # Window
    win = visual.Window(
        size=CONFIG['screen_size'],
        fullscr=CONFIG['fullscreen'],
        color=CONFIG['background_color'],
        units='norm',
        allowGUI=False,
    )
    win.mouseVisible = True
    
    kb = keyboard.Keyboard()
    mouse = event.Mouse(win=win, visible=True)
    
    # Visual components
    components = {
        'fixation': visual.TextStim(win, text='+', color=CONFIG['text_color'],
                                    height=0.08),
        'instruction': visual.TextStim(
            win,
            text='Move the cursor: Left/Right = Valence  |  Up/Down = Arousal',
            color=CONFIG['text_color'], height=0.06, bold=True,
            pos=[0, 0.87], wrapWidth=1.8
        ),
        'washout_text': visual.TextStim(
            win, text='+', color=[0.3, 0.3, 0.3], height=0.06
        ),
        'global_clock': core.Clock(),
    }
    
    # Build the 2D affect grid
    grid_components = build_affect_grid(win)
    
    # CSV writers
    continuous_fieldnames = [
        'participant_id','block', 'trial_num', 'stim_id',
        'stim_source', 'frame', 'audio_time', 'global_time',
        'arousal', 'valence', 'cursor_x', 'cursor_y'
    ]
    summary_fieldnames = [
        'participant_id', 'block', 'trial_num', 'stim_id',
        'stim_source', 'file_path',
        'clip_duration', 'end_arousal', 'end_valence',
        'overall_arousal', 'overall_valence', 'trial_start_global'
    ]
    
    with open(continuous_file, 'w', newline='') as cf, \
         open(summary_file, 'w', newline='') as sf:
        continuous_writer = csv.DictWriter(cf, fieldnames=continuous_fieldnames)
        summary_writer = csv.DictWriter(sf, fieldnames=summary_fieldnames)
        continuous_writer.writeheader()
        summary_writer.writeheader()
        
        # --- WELCOME ---
        show_instructions(win,
            "Welcome!\n\n"
            "In this experiment, you will hear music excerpts.\n"
            "For each one, you will rate your feelings on a 2D AFFECT GRID:\n\n"
            " X-axis (Valence): Unpleasant  to  Pleasant\n"
            " Y-axis (Arousal): Low  to  High\n\n"
            "WHILE LISTENING:\n"
            "Move the cursor on the grid to express how you feel.\n"
            "Update it continuously as your feelings change.\n\n"
            "AFTER EACH CLIP the grid turns RED:\n"
            "Place the cursor at your OVERALL emotional response,\n"
            "then LEFT-CLICK to confirm.\n\n"
            "You will get a short break every 6 clips.\n\n"
            "Press SPACE to continue.",
            kb
        )
        
        # PRACTICE
        if len(practice_df) > 0:
            run_practice(win, components, grid_components, exp_info, kb, mouse,
                         practice_df)
        
        # MAIN BLOCKS
        for block_idx, (block_label, block_trials) in enumerate(blocks):
            show_instructions(win,
                f"BLOCK {block_idx + 1} of {len(blocks)}\n\n"
                f"You will now hear 24 music excerpts (30 seconds each).\n"
                "You will get a short break every 6 clips.\n"
                "You can continue whenever you're ready.\n\n"
                "Press SPACE when ready to begin.",
                kb
            )
            
            for trial_idx, (_, trial) in enumerate(block_trials.iterrows()):
                result = run_trial(
                    win, trial, components, grid_components, exp_info,
                    trial_num=trial_idx + 1,
                    block_label=block_label,
                    continuous_writer=continuous_writer,
                    summary_writer=summary_writer,
                    kb=kb, mouse=mouse
                )
                if result == 'quit':
                    cf.flush(); sf.flush()
                    win.close()
                    core.quit()
                cf.flush()
                sf.flush()

                # Mid-block break every BREAK_EVERY clips 
                clips_done = trial_idx + 1
                is_last_clip = clips_done == len(block_trials)
                if clips_done % BREAK_EVERY == 0 and not is_last_clip:
                    show_instructions(win,
                        f"Break time!\n\n"
                        f"You have completed {clips_done} of {len(block_trials)} clips in this block.\n\n"
                        "Take a rest. Press SPACE whenever you're ready to continue.",
                        kb
                    )
            
            # Between-block break 
            if block_idx < len(blocks) - 1:
                show_instructions(win,
                    f"Block {block_idx + 1} complete!\n\n"
                    "Take a longer break before Block 2.\n\n"
                    "Press SPACE when you're ready to continue.",
                    kb
                )
        
        # DEBRIEF
        show_instructions(win,
            "Experiment complete!\n\n"
            "Thank you for participating.\n\n"
            "Press SPACE to exit.",
            kb
        )
    
    win.close()
    core.quit()


if __name__ == '__main__':
    main()