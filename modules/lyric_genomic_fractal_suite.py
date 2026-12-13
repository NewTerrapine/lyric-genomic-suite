import os
import sys
import math
import zipfile
import subprocess
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any

import numpy as np

# Ensure house style is available for visualization
sys.path.insert(0, "/workspace/skill_scripts/data-craft")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import house
from house import theme, color as C, fmt, annotate as A

# -----------------------------------------------------------------------------
# FUNCTION 1: Phonetic Stress to Genomic Reading Frame Gating
# -----------------------------------------------------------------------------

def phonetic_frame_filter(
    dna_sequence: str,
    lyric_text: str,
    stress_pattern: List[float] = None
) -> Dict[str, Any]:
    """
    Maps phonetic stress envelopes to 3 concurrent genomic reading frames.
    
    Parameters:
    -----------
    dna_sequence : str
        Linear DNA sequence (A, C, G, T).
    lyric_text : str
        Song lyric line or poetic phrase.
    stress_pattern : List[float], optional
        Empirical or rhythmic stress weights [0.0 to 1.0].
        If None, generates an iambic / trochaic metric stress wave from lyric_text.
        
    Returns:
    --------
    Dict containing multi-frame ORF activations, gated sequence points,
    and acoustic parameter maps (pitch, velocity, envelope).
    """
    dna = dna_sequence.upper().replace(" ", "").replace("\n", "")
    
    # 1. Generate or normalize phonetic stress wave
    if stress_pattern is None:
        words = lyric_text.split()
        stress = []
        for i, word in enumerate(words):
            for j, char in enumerate(word):
                w = 1.0 if (i + j) % 2 == 1 else 0.35
                stress.append(w)
        if not stress:
            stress = [0.5]
    else:
        stress = stress_pattern
        
    # Interpolate stress wave to match codon length of DNA
    num_codons = len(dna) // 3
    if num_codons == 0:
        raise ValueError("DNA sequence must contain at least 3 nucleotides.")
        
    stress_interp = np.interp(
        np.linspace(0, len(stress) - 1, num_codons),
        np.arange(len(stress)),
        stress
    )
    
    # 2. Parse 3 concurrent reading frames
    frames_data = {}
    start_codons = {"ATG"}
    stop_codons = {"TAA", "TAG", "TGA"}
    
    # Standard base to MIDI pitch map (Pentatonic C-major: C4, E4, G4, A4, C5)
    base_pitch_map = {'A': 60, 'C': 64, 'G': 67, 'T': 72}
    
    for frame_idx in range(3):
        gated_events = []
        active_orf = False
        for idx in range(num_codons):
            start = frame_idx + idx * 3
            if start + 3 > len(dna):
                break
            codon = dna[start:start+3]
            s_val = float(stress_interp[idx]) if idx < len(stress_interp) else 0.5
            
            # ORF state machine
            if codon in start_codons:
                active_orf = True
            elif codon in stop_codons:
                active_orf = False
                
            is_retained = s_val >= 0.45 or active_orf
            
            # Base pitches for this codon
            pitches = [base_pitch_map.get(b, 60) for b in codon]
            avg_pitch = float(np.mean(pitches))
            if active_orf:
                avg_pitch += 12.0  # Octave boost for coding ORFs
                
            velocity = int(s_val * 127) if is_retained else 0
            
            gated_events.append({
                'codon_idx': idx,
                'codon': codon,
                'stress_val': float(s_val),
                'active_orf': active_orf,
                'retained': is_retained,
                'pitch': avg_pitch,
                'velocity': velocity,
                'frame': frame_idx + 1
            })
            
        frames_data[f"frame_{frame_idx+1}"] = {
            'codons_count': len(gated_events),
            'retained_count': sum(1 for e in gated_events if e['retained']),
            'retention_rate': sum(1 for e in gated_events if e['retained']) / max(1, len(gated_events)),
            'events': gated_events
        }
        
    return {
        'dna_length': len(dna),
        'lyric_text': lyric_text,
        'stress_wave': stress_interp.tolist(),
        'frames': frames_data
    }


# -----------------------------------------------------------------------------
# FUNCTION 2: Text Embedding & DNA CGR + Box-Counting Multifractal Analysis
# -----------------------------------------------------------------------------

def text_embedding_cgr_boxcount(
    text_corpus: List[str],
    dna_sequence: str,
    grid_resolutions: List[int] = [2, 4, 8, 16, 32, 64]
) -> Dict[str, Any]:
    """
    Computes 2D CGR coordinates, Frequency CGR matrices, and multi-scale
    box-counting fractal dimensions comparing textual data against genomic sequence.
    """
    dna = dna_sequence.upper().replace(" ", "").replace("\n", "")
    
    # 1. CGR for DNA
    vertices = {
        'A': np.array([0.0, 1.0]),
        'C': np.array([1.0, 1.0]),
        'G': np.array([1.0, 0.0]),
        'T': np.array([0.0, 0.0])
    }
    
    dna_coords = []
    curr = np.array([0.5, 0.5])
    for base in dna:
        if base in vertices:
            curr = 0.5 * (curr + vertices[base])
            dna_coords.append(curr.copy())
    dna_coords = np.array(dna_coords) if len(dna_coords) > 0 else np.empty((0, 2))
    
    # 2. CGR for Text (simplified vowel/consonant mapping into unit square)
    full_text = " ".join(text_corpus).upper()
    vowels = set("AEIOU")
    cons1 = set("BCDFGHJKLM")
    cons2 = set("NPQRSTVWXYZ")
    
    text_coords = []
    curr = np.array([0.5, 0.5])
    for c in full_text:
        if c in vowels:
            v = np.array([0.0, 1.0])
        elif c in cons1:
            v = np.array([1.0, 1.0])
        elif c in cons2:
            v = np.array([1.0, 0.0])
        elif c.isalnum():
            v = np.array([0.0, 0.0])
        else:
            continue
        curr = 0.5 * (curr + v)
        text_coords.append(curr.copy())
    text_coords = np.array(text_coords) if len(text_coords) > 0 else np.empty((0, 2))
    
    # 3. Box-counting
    def calculate_box_counting(coords: np.ndarray, res_list: List[int]) -> Tuple[float, List[int]]:
        if len(coords) == 0:
            return 0.0, [0]*len(res_list)
            
        counts = []
        for res in res_list:
            grid_x = np.floor(np.clip(coords[:, 0], 0, 0.999999) * res).astype(int)
            grid_y = np.floor(np.clip(coords[:, 1], 0, 0.999999) * res).astype(int)
            unique_boxes = set(zip(grid_x, grid_y))
            counts.append(len(unique_boxes))
            
        log_inv_delta = np.log(np.array(res_list))
        log_counts = np.log(np.array(counts) + 1e-10)
        slope, _ = np.polyfit(log_inv_delta, log_counts, 1)
        return float(slope), counts

    d_dna, counts_dna = calculate_box_counting(dna_coords, grid_resolutions)
    d_text, counts_text = calculate_box_counting(text_coords, grid_resolutions)
    
    # 4. DFA Hurst Exponent
    def calculate_hurst(signal: np.ndarray) -> float:
        if len(signal) < 10:
            return 0.5
        y = np.cumsum(signal - np.mean(signal))
        n = len(y)
        scales = np.unique(np.logspace(0.7, np.log10(n//4), num=10).astype(int))
        scales = [s for s in scales if s >= 4]
        if not scales:
            return 0.5
            
        fluctuations = []
        for s in scales:
            num_segments = n // s
            if num_segments == 0:
                continue
            rms = []
            for i in range(num_segments):
                segment = y[i*s : (i+1)*s]
                x = np.arange(s)
                p = np.polyfit(x, segment, 1)
                trend = np.polyval(p, x)
                rms.append(np.sqrt(np.mean((segment - trend)**2)))
            fluctuations.append(np.mean(rms))
            
        if len(fluctuations) < 2:
            return 0.5
        h_slope, _ = np.polyfit(np.log(scales[:len(fluctuations)]), np.log(np.array(fluctuations) + 1e-10), 1)
        return float(np.clip(h_slope, 0.0, 1.0))

    dna_signal = np.array([1 if b in 'CG' else -1 for b in dna])
    text_signal = np.array([1 if c in vowels else -1 for c in full_text if c.isalnum()])
    
    h_dna = calculate_hurst(dna_signal)
    h_text = calculate_hurst(text_signal)
    
    return {
        'grid_resolutions': grid_resolutions,
        'dna_box_counts': counts_dna,
        'text_box_counts': counts_text,
        'fractal_dimension_dna': round(d_dna, 4),
        'fractal_dimension_text': round(d_text, 4),
        'hurst_exponent_dna': round(h_dna, 4),
        'hurst_exponent_text': round(h_text, 4),
    }


# -----------------------------------------------------------------------------
# Embedded test suite & dashboard generation
# -----------------------------------------------------------------------------

def run_suite_tests():
    """Minimal self-test with sample DNA and lyric text."""
    sample_dna = (
        "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"
        "ATCGATCGTAGCTAGCTAGCTAGCATGCATGCATGCATG"
        "CGTACGTACGTACGTACGTACGTAGCTAGCTAGCTAGCTA"
    )
    sample_lyric = "In the stride of the helix rhythm binds the codon flow"
    
    filter_results = phonetic_frame_filter(sample_dna, sample_lyric)
    fractal_results = text_embedding_cgr_boxcount([sample_lyric], sample_dna)
    
    print("=== Phonetic Frame Filter ===")
    for fname, fdata in filter_results['frames'].items():
        print(f"  {fname}: retention={fdata['retention_rate']:.1%}  retained={fdata['retained_count']}/{fdata['codons_count']}")
    
    print("\n=== CGR Box-Counting & Hurst ===")
    print(f"  DNA  D={fractal_results['fractal_dimension_dna']:.3f}  H={fractal_results['hurst_exponent_dna']:.3f}")
    print(f"  Text D={fractal_results['fractal_dimension_text']:.3f}  H={fractal_results['hurst_exponent_text']:.3f}")
    
    return filter_results, fractal_results


if __name__ == "__main__":
    filter_results, fractal_results = run_suite_tests()
    
    # Dashboard generation requires the local 'house' theme helper.
    # If unavailable, the numeric tests above still complete successfully.
    try:
        theme.apply("report")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        
        f1_rate = filter_results['frames']['frame_1']['retention_rate'] * 100
        f2_rate = filter_results['frames']['frame_2']['retention_rate'] * 100
        f3_rate = filter_results['frames']['frame_3']['retention_rate'] * 100
        
        frames = ['Frame 1', 'Frame 2', 'Frame 3']
        rates = [f1_rate, f2_rate, f3_rate]
        
        bars = axes[0].bar(frames, rates, color=[C.OKABE_ITO[0], C.OKABE_ITO[1], C.OKABE_ITO[2]], width=0.55)
        axes[0].set_ylim(0, 100)
        axes[0].set_ylabel("Gated Sequence Retention (%)")
        axes[0].set_title("Phonetic Stress Mask Gating Across Reading Frames")
        for bar in bars:
            height = bar.get_height()
            axes[0].annotate(f'{height:.1f}%',
                             xy=(bar.get_x() + bar.get_width() / 2, height),
                             xytext=(0, 3),
                             textcoords="offset points",
                             ha='center', va='bottom', fontweight='bold')
        theme.declutter(axes[0])
        
        res_list = fractal_results['grid_resolutions']
        inv_delta = np.log2(res_list)
        log_dna = np.log2(fractal_results['dna_box_counts'])
        log_text = np.log2(fractal_results['text_box_counts'])
        
        axes[1].plot(inv_delta, log_dna, 'o-', color=C.OKABE_ITO[0], linewidth=2.5, label=f"DNA Sequence (D = {fractal_results['fractal_dimension_dna']:.2f})")
        axes[1].plot(inv_delta, log_text, 's--', color=C.OKABE_ITO[3], linewidth=2.5, label=f"Lyric Text (D = {fractal_results['fractal_dimension_text']:.2f})")
        axes[1].set_xlabel("Grid Resolution Scale log2(1/delta)")
        axes[1].set_ylabel("Occupied Box Count log2(N)")
        axes[1].set_title("Multi-Scale Box-Counting Fractal Dimensions")
        axes[1].legend(frameon=False)
        theme.declutter(axes[1])
        
        theme.title(fig, "Modular Fractal Suite: Phonetic Reading Frames & Box-Counting Scaling",
                    "Cross-domain synthesis of genomic sequences and lyrical text structures")
        theme.source(fig, "Source: Internal Fractal Analysis & Sonification Pipeline v4.0.0")
        
        os.makedirs("/workspace/scratch", exist_ok=True)
        out_img = "/workspace/scratch/lyric_genomic_suite_dashboard.png"
        house.save(fig, out_img)
        plt.close(fig)
        print(f"Generated visual dashboard at {out_img}")
    except Exception as e:
        print(f"Dashboard generation skipped (theme helper unavailable): {e}")
