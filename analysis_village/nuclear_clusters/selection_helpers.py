import pandas as pd
import numpy as np
from os import path, makedirs
from datetime import datetime

import uproot
from matplotlib import gridspec
import matplotlib.pyplot as plt

import sys
sys.path.append('/exp/sbnd/app/users/abeever/cafpyana/cafpyana/')
from pyanalib.split_df_helpers import *
import pyanalib.pandas_helpers as ph
import pyanalib.stat_helpers as sh
from makedf.util import *

def InFV_trk(data): # cm
    xmin = -190.
    ymin = -190.
    zmin = 10.
    xmax = 190.
    ymax =  190.
    zmax =  450.
    return (data.x > xmin) & (data.x < xmax) & (data.y > ymin) & (data.y < ymax) & (data.z > zmin) & (data.z < zmax)

def InFV(data): # cm
    xmin = -190.
    ymin = -190.
    zmin = 10.
    xmax = 190.
    ymax =  190.
    zmax =  450.
    return (np.abs(data.x) > 10) & (np.abs(data.x) < 190) & (data.y > ymin) & (data.y < ymax) & (data.z > zmin) & (data.z < zmax)

def InFV_xy(data): # cm
    xmin = 10.
    ymin = -190.
    xmax = 190.
    ymax =  190.
    return (np.abs(data.x) > xmin) & (np.abs(data.x) < xmax) & (data.y > ymin) & (data.y < ymax)

## Vetoing high y and high z region
def InFV_nohiyz(data):
    xmin = 10.
    xmax = 190.
    zmin = 10.
    zmax = 450.
    ymax_highz = 100.
    pass_xz = (np.abs(data.x) > xmin) & (np.abs(data.x) < xmax) & (data.z > zmin) & (data.z < zmax)
    pass_y = ((data.z < 250) & (np.abs(data.y) < 190.)) | ((data.z > 250) & (data.y > -190.) & (data.y < ymax_highz))
    return pass_xz & pass_y

def InFV_nohiyz_trk(data):
    xmax = 190.
    zmin = 10.
    zmax = 450.
    ymax_highz = 100.
    pass_xz = (np.abs(data.x) < xmax) & (data.z > zmin) & (data.z < zmax)
    pass_y = ((data.z < 250) & (np.abs(data.y) < 190.)) | ((data.z > 250) & (data.y > -190.) & (data.y < ymax_highz))
    return pass_xz & pass_y

## -- truth level flags
def Signal(df): # definition
    is_fv = InFV_nohiyz(df.position)
    is_1Dx = (df.nmu == 1) & (df.nd_43MeV >= 1)
    return is_fv & is_1Dx

def OnlyProtons(df):
    is_fv = InFV_nohiyz(df.position)
    is_1p0dX = (df.nmu == 1) & (df.nd == 0) & (df.nt == 0) & (df.nhe3 == 0) & (df.na == 0)
    return is_fv & is_1p0dX

def ShortDeuteron(df):
    is_fv = InFV_nohiyz(df.position)
    is_1d_short = (df.nmu == 1) & (df.nd >= 1) & (df.nd_43MeV == 0)
    return is_fv & is_1d_short

def OtherClusters(df):
    is_fv = InFV_nohiyz(df.position)
    is_1cX = (df.nmu == 1) & (df.nd == 0) & (df.nt + df.nhe3 + df.na > 0)
    return is_fv & is_1cX

def numuCC1d(df):
    is_numuCC1d = (df.nmu_100MeV == 1) & (df.nd_65MeV == 1)
    return is_numuCC1d

def numuCCNd(df):
    is_numuCCNd = (df.nmu_100MeV == 1) & (df.nd_65MeV > 1)
    return is_numuCCNd

def numuCC0d1p(df):
    is_numuCC0d1p = (df.nmu_100MeV == 1) & (df.nd_65MeV == 0) & (df.np_46MeV == 1)
    return is_numuCC0d1p

def numuCC0dNp(df):
    is_numuCC0dNp = (df.nmu_100MeV == 1) & (df.nd_65MeV == 0) & (df.np_46MeV > 1)
    return is_numuCC0dNp

def numuCCNd_OOPS(df):
    is_numuCCNd_OOPS = (df.nmu_100MeV == 1) & (df.nd_65MeV == 0) & (df.np_46MeV == 0) & (df.nd > 0)
    return is_numuCCNd_OOPS

def numuCC0dNp_OOPS(df):
    is_numuCC0dNp_OOPS = (df.nmu_100MeV == 1) & (df.nd_65MeV == 0) & (df.np_46MeV == 0) & (df.nd == 0) & (df.np > 0)
    return is_numuCC0dNp_OOPS

def numuCC_OOPS (df):
    is_numuCC_OOPS = (df.nmu_100MeV == 0) & (df.nmu == 1)
    return is_numuCC_OOPS

def numuCC0d0p(df):
    is_numuCC0d0p = (df.nmu_100MeV == 1) & (df.nd == 0) & (df.np == 0)
    return is_numuCC0d0p

def nuCC (df):
    is_nuCC = (df.iscc == 1) & (df.nmu == 0)
    return is_nuCC

def nuint_categ_col(mcnu_df):
## For MC BNB + cosmic GENIE+INCL sample
    is_fv = InFV(mcnu_df.position)    
    is_cc = mcnu_df.iscc
    is_numuCC1d = numuCC1d(mcnu_df)
    is_numuCCNd = numuCCNd(mcnu_df)
    is_numuCC0d1p = numuCC0d1p(mcnu_df)
    is_numuCC0dNp = numuCC0dNp(mcnu_df)
    is_numuCCNd_OOPS = numuCCNd_OOPS(mcnu_df)
    is_numuCC0dNp_OOPS = numuCC0dNp_OOPS(mcnu_df)
    is_numuCC_OOPS = numuCC_OOPS(mcnu_df)
    is_numuCC0d0p = numuCC0d0p(mcnu_df)
    is_nuCC = nuCC(mcnu_df)

    try :
        nuint_categ = pd.Series(-4, index=mcnu_df.index)
        #print(f"done init nuint_categ")
    except Exception as e:
        print(f"Error init nuint_categ")

    nuint_categ[is_fv & is_cc & is_numuCC1d] = 1
    nuint_categ[is_fv & is_cc & is_numuCCNd] = 2
    nuint_categ[is_fv & is_cc & is_numuCC0d1p] = 3
    nuint_categ[is_fv & is_cc & is_numuCC0dNp] = 4
    nuint_categ[is_fv & is_cc & is_numuCCNd_OOPS] = 5
    nuint_categ[is_fv & is_cc & is_numuCC0dNp_OOPS] = 6
    nuint_categ[is_fv & is_cc & is_numuCC_OOPS] = 7
    nuint_categ[is_fv & is_cc & is_numuCC0d0p] = 8
    nuint_categ[is_fv & is_cc & is_nuCC] = 9
    nuint_categ[is_fv & ~is_cc] = 0
    nuint_categ[~is_fv] = -1

    mcnu_df['nuint_categ'] = nuint_categ

mode_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, -1, -2, -3]
mode_labels = ["$\\nu_\\mu$CC1d","$\\nu_\\mu$CCNd", "$\\nu_\\mu$CC0d1p", "$\\nu_\\mu$CC0dNp", "$\\nu_\\mu$CCNd OOPS", "$\\nu_\\mu$CC0dNp OOPS", "$\\nu_\\mu$CC OOPS", "$\\nu_\\mu$CC0d0p", "$\\nu_x$", "NC", "Non-FV", "MC Cosmic", "Intime Cosmics"]
colors = ['#440099',           
          '#e7004c', 
          '#ff9664',
          '#004d40', 
          '#00bbcc',  
          '#2ca02c',  
          '#9c6ed6',  
          '#ffc107',  
          '#2e085d',  
          '#ff6371',  
          '#550000',
          '#3f3f3f',
          '#7f7f7f'
          ]

def draw_reco_stacked_hist_incl(var_mc, var_offbeam_data, intime_gate_scale, is_logx, is_logy,
                           title_x, title_y, x_min, x_max, nbins, outname, pot_scale, target_pot, draw_density=False):
    
    ## Define the output figure to have two pads
    fig, ax_main = plt.subplots(figsize=(8, 5))
    #fig = plt.figure(figsize=(8, 8), dpi=100)
    #gs = gridspec.GridSpec(2, 1, height_ratios=[5, 1], hspace=0.10)
    #ax_main = fig.add_subplot(gs[0])
    #ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)
    
    if is_logx:
        ax_main.set_xscale('log')
        #ax_ratio.set_xscale('log')        
    if is_logy:
        ax_main.set_yscale('log')


    ax_main.set_xlabel(title_x, fontsize = 14)  # Only bottom has x-label
    ax_main.set_ylabel(title_y, fontsize = 14)
    #ax_ratio.set_ylabel("Data/MC", fontsize=12)
    #ax_ratio.set_xlabel(title_x, fontsize = 20)

    #ax_ratio.axhline(1.0, color='red', linestyle='--', linewidth=1)
    #ax_ratio.set_ylabel("Data/MC", fontsize=12)
    #ax_ratio.set_xlabel(title_x, fontsize=12)
    #ax_ratio.set_ylim(0.5, 1.5)
    #ax_ratio.tick_params(width=2, length=6)
    #for spine in ax_ratio.spines.values():
    #    spine.set_linewidth(2)

    #plt.setp(ax_main.get_xticklabels(), visible=False)

    ## Defind binning
    if is_logx:
        bins = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bins = np.linspace(x_min, x_max, nbins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

    ## Define data for MC
    all_mc_data = var_mc + var_offbeam_data
    all_weights = (
        [np.ones_like(data) * pot_scale for data in var_mc] +
        [np.ones_like(data) * intime_gate_scale for data in var_offbeam_data]
    )
    each_mc_hist_data = [np.histogram(data, bins=bins, weights=w)[0] for data, w in zip(all_mc_data, all_weights)]
    total_mc = np.sum(each_mc_hist_data, axis=0)

    ## Plot stacked MC
    hist_data, bins, _ = ax_main.hist(all_mc_data,
                                      bins=bins,
                                      weights=all_weights,
                                      stacked=True,
                                      color=colors,
                                      label=mode_labels,
                                      edgecolor='none',
                                      linewidth=0,
                                      density=draw_density,
                                      histtype='stepfilled')

    max_y = np.max(total_mc)

    ## Plot MC stat error box
    each_mc_hist_data = []
    each_mc_hist_err2 = []  # sum of squared weights for error

    for data, w in zip(all_mc_data, all_weights):
        hist_vals, _ = np.histogram(data, bins=bins, weights=w)
        hist_err2, _ = np.histogram(data, bins=bins, weights=np.square(w))
        each_mc_hist_data.append(hist_vals)
        each_mc_hist_err2.append(hist_err2)

    total_mc = np.sum(each_mc_hist_data, axis=0)
    total_mc_err2 = np.sum(each_mc_hist_err2, axis=0)
    mc_stat_err = np.sqrt(total_mc_err2)
    #mc_stat_err = np.sqrt(total_mc)

    stat_err_plot = ax_main.bar(
       bin_centers,
        2 * mc_stat_err,
        width=np.diff(bins),
        bottom=total_mc - mc_stat_err,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ax_main.tick_params(width=2, length=10, labelsize = "12")
    for spine in ax_main.spines.values():
        spine.set_linewidth(2)

    ## Draw Ratio error bar
    #mc_stat_err_ratio = mc_stat_err / total_mc
    #mc_content_ratio = total_mc / total_mc
    #mc_stat_err_ratio = np.nan_to_num(mc_stat_err_ratio, nan=0.)
    #mc_content_ratio = np.nan_to_num(mc_content_ratio, nan=-999.)
    #ax_ratio.bar(
    #    bin_centers,
    #    2*mc_stat_err_ratio,
    #    width=np.diff(bins),
    #    bottom=mc_content_ratio - mc_stat_err_ratio,
    #    facecolor='none',             # transparent fill
    #    edgecolor='black',            # outline color of the hatching
    #    hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
    #    linewidth=0.0,
    #    label='MC Stat. Unc.'
    #)

    ax_main.set_ylabel("Events (POT = %.2e)" % target_pot, fontsize = "14")
    if draw_density:
        ax_main.set_ylabel("A.U.", fontsize = "14")

    ## Set ax_main axes variables
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(0.0, max_y * 1.5)
    if is_logy:
        ax_main.set_ylim(0.1, max_y * 600)
    
    # Legend with fractions
    accum_sum = [np.sum(data) for data in hist_data]
    accum_sum = [0.] + accum_sum
    total_sum = accum_sum[-1]
    individual_sums = [accum_sum[i + 1] - accum_sum[i] for i in range(len(accum_sum) - 1)]
    fractions = [(count / total_sum) * 100 for count in individual_sums]
    legend_labels = [f"{label} ({frac:.1f}%)" for label, frac in zip(mode_labels[::-1], fractions[::-1])]
    first_legend = ax_main.legend(legend_labels, loc='upper left', fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(0.04, 0.98))

    second_legend = ax_main.legend([stat_err_plot], [f"Total MC Stat. Unc. ({total_sum:.0f})"], loc='upper left', frameon=False, bbox_to_anchor=(0.04, 0.76), fontsize = 8, ncol = 3)

    ax_main.add_artist(first_legend)

    #legend_labels_ratio = ["y=1", "MC (Stat. Only)", "Data/MC"]
    #ax_ratio.legend(legend_labels_ratio, loc='upper left', fontsize=6, frameon=False, ncol=3, bbox_to_anchor=(0.05, 0.98))


    ax_main.text(0.00, 1.02, "SBND " + sample_str + ", Preliminary",
                 transform=ax_main.transAxes, fontsize=14, fontweight='bold')

    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.show()
    plt.close()

    return total_mc

def draw_reco_stacked_hist_standard(var_mc, var_offbeam_data, intime_gate_scale, is_logx, is_logy,
                           title_x, title_y, x_min, x_max, nbins, outname, pot_scale, target_pot, total_mc_incl, draw_density=False):
    
    ## Define the output figure to have two pads
    fig, ax_main = plt.subplots(figsize=(8, 5))
    #fig = plt.figure(figsize=(8, 8), dpi=100)
    #gs = gridspec.GridSpec(2, 1, height_ratios=[5, 1], hspace=0.10)
    #ax_main = fig.add_subplot(gs[0])
    #ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)
    
    if is_logx:
        ax_main.set_xscale('log')
        #ax_ratio.set_xscale('log')        
    if is_logy:
        ax_main.set_yscale('log')


    ax_main.set_xlabel(title_x, fontsize = 14)  # Only bottom has x-label
    ax_main.set_ylabel(title_y, fontsize = 14)
    #ax_ratio.set_ylabel("Data/MC", fontsize=12)
    #ax_ratio.set_xlabel(title_x, fontsize = 20)

    #ax_ratio.axhline(1.0, color='red', linestyle='--', linewidth=1)
    #ax_ratio.set_ylabel("Data/MC", fontsize=12)
    #ax_ratio.set_xlabel(title_x, fontsize=12)
    #ax_ratio.set_ylim(0.5, 1.5)
    #ax_ratio.tick_params(width=2, length=6)
    #for spine in ax_ratio.spines.values():
    #    spine.set_linewidth(2)

    #plt.setp(ax_main.get_xticklabels(), visible=False)

    ## Defind binning
    if is_logx:
        bins = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bins = np.linspace(x_min, x_max, nbins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

    ## Define data for MC
    all_mc_data = var_mc + var_offbeam_data
    all_weights = (
        [np.ones_like(data) * pot_scale for data in var_mc] +
        [np.ones_like(data) * intime_gate_scale for data in var_offbeam_data]
    )
    each_mc_hist_data = [np.histogram(data, bins=bins, weights=w)[0] for data, w in zip(all_mc_data, all_weights)]
    total_mc = np.sum(each_mc_hist_data, axis=0)

    ## Plot stacked MC
    hist_data, bins, _ = ax_main.hist(all_mc_data,
                                      bins=bins,
                                      weights=all_weights,
                                      stacked=True,
                                      color=colors,
                                      label=mode_labels,
                                      edgecolor='none',
                                      linewidth=0,
                                      density=draw_density,
                                      histtype='stepfilled')

    #max_y = np.max(total_mc)

    ## Plot MC stat error box
    each_mc_hist_data = []
    each_mc_hist_err2 = []  # sum of squared weights for error

    for data, w in zip(all_mc_data, all_weights):
        hist_vals, _ = np.histogram(data, bins=bins, weights=w)
        hist_err2, _ = np.histogram(data, bins=bins, weights=np.square(w))
        each_mc_hist_data.append(hist_vals)
        each_mc_hist_err2.append(hist_err2)

    total_mc = np.sum(each_mc_hist_data, axis=0)
    total_mc_err2 = np.sum(each_mc_hist_err2, axis=0)
    mc_stat_err = np.sqrt(total_mc_err2)
    #mc_stat_err = np.sqrt(total_mc)

    stat_err_plot = ax_main.bar(
       bin_centers,
        2 * mc_stat_err,
        width=np.diff(bins),
        bottom=total_mc - mc_stat_err,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ax_main.tick_params(width=2, length=10, labelsize = "12")
    for spine in ax_main.spines.values():
        spine.set_linewidth(2)

    ax_main.hist(bin_centers, bins=bins, weights=total_mc_incl, histtype = "step", color = "black", linestyle = "dashed")
    incl_plot = ax_main.bar([-999999], [1], linewidth = 1, linestyle = "dashed", edgecolor = "black", facecolor = "none") #fake plot for INCL legend entry

    max_y = np.max(total_mc_incl)

    ## Draw Ratio error bar
    #mc_stat_err_ratio = mc_stat_err / total_mc
    #mc_content_ratio = total_mc / total_mc
    #mc_stat_err_ratio = np.nan_to_num(mc_stat_err_ratio, nan=0.)
    #mc_content_ratio = np.nan_to_num(mc_content_ratio, nan=-999.)
    #ax_ratio.bar(
    #    bin_centers,
    #    2*mc_stat_err_ratio,
    #    width=np.diff(bins),
    #    bottom=mc_content_ratio - mc_stat_err_ratio,
    #    facecolor='none',             # transparent fill
    #    edgecolor='black',            # outline color of the hatching
    #    hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
    #    linewidth=0.0,
    #    label='MC Stat. Unc.'
    #)

    ax_main.set_ylabel("Events (POT = %.2e)" % target_pot, fontsize = 14)
    if draw_density:
        ax_main.set_ylabel("A.U.", fontsize = 14)

    ## Set ax_main axes variables
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(0.0, max_y * 1.5)
    if is_logy:
        ax_main.set_ylim(0.1, max_y * 600)
    
    # Legend with fractions
    accum_sum = [np.sum(data) for data in hist_data]
    accum_sum = [0.] + accum_sum
    total_sum = accum_sum[-1]
    individual_sums = [accum_sum[i + 1] - accum_sum[i] for i in range(len(accum_sum) - 1)]
    fractions = [(count / total_sum) * 100 for count in individual_sums]
    legend_labels = [f"{label} ({frac:.1f}%)" for label, frac in zip(mode_labels[::-1], fractions[::-1])]
    #if(total > 0):
        #legend_labels = [legend_labels, "GENIE+INCL"]

    first_legend = ax_main.legend(legend_labels, loc='upper left', fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(0.05, 0.98))
    second_legend = ax_main.legend([stat_err_plot, incl_plot], [f"Total MC Stat. Unc. ({total_sum:.0f})", "GENIE+INCL"], loc='upper left', frameon=False, bbox_to_anchor=(0.05, 0.76), fontsize=8, ncol = 3)

    ax_main.add_artist(first_legend)

    #legend_labels_ratio = ["y=1", "MC (Stat. Only)", "Data/MC"]
    #ax_ratio.legend(legend_labels_ratio, loc='upper left', fontsize=6, frameon=False, ncol=3, bbox_to_anchor=(0.05, 0.98))


    ax_main.text(0.00, 1.02, "SBND " + sample_str + ", Preliminary",
                 transform=ax_main.transAxes, fontsize=14, fontweight='bold')

    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.show()
    plt.close()

    return total_sum

def draw_mc_shape_per_slc_incl(mc_genie_incl_df, offbeam_df, intime_gate_scale, column, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, target_pot, is_logx = False, is_logy = False):
    nuint_categ_col = ('gen', 'nuint_categ', '', '', '', '')

    mc_genie_incl_df_per_slc = mc_genie_incl_df.groupby([('FileIndex'),('__ntuple'), ('entry'), ('rec.slc..index')])[[column, nuint_categ_col]].first()
    data_offbeam_df_per_slc = offbeam_df.groupby([('__ntuple'), ('entry'), ('rec.slc..index')])[[column, nuint_categ_col]].first()
    
    mode_list_mc = [m for m in mode_list if ((m != -3) and (m != -4))]
    var_mc_genie_incl = [mc_genie_incl_df_per_slc[mc_genie_incl_df_per_slc[nuint_categ_col] == mode][column]for mode in mode_list_mc]
    var_data_offbeam = [data_offbeam_df_per_slc[data_offbeam_df_per_slc[nuint_categ_col] == -3][column]]
    
    total = draw_reco_stacked_hist_incl(var_mc_genie_incl, var_data_offbeam, intime_gate_scale, is_logx, is_logy, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, target_pot, False)
    return total

def draw_mc_shape_per_slc_standard(mc_genie_incl_df, offbeam_df, intime_gate_scale, column, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, target_pot, total_mc_incl, is_logx = False, is_logy = False):
    nuint_categ_col = ('gen', 'nuint_categ', '', '', '', '')

    mc_genie_incl_df_per_slc = mc_genie_incl_df.groupby([('FileIndex'),('__ntuple'), ('entry'), ('rec.slc..index')])[[column, nuint_categ_col]].first()
    data_offbeam_df_per_slc = offbeam_df.groupby([('__ntuple'), ('entry'), ('rec.slc..index')])[[column, nuint_categ_col]].first()
    
    mode_list_mc = [m for m in mode_list if ((m != -3) and (m != -4))]
    var_mc_genie_incl = [mc_genie_incl_df_per_slc[mc_genie_incl_df_per_slc[nuint_categ_col] == mode][column]for mode in mode_list_mc]
    var_data_offbeam = [data_offbeam_df_per_slc[data_offbeam_df_per_slc[nuint_categ_col] == -3][column]]
    
    draw_reco_stacked_hist_standard(var_mc_genie_incl, var_data_offbeam, intime_gate_scale, is_logx, is_logy, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, target_pot, total_mc_incl, False)
    
def combine_evt_mcnu(dfs):
    dfs["mcnu"].columns = pd.MultiIndex.from_tuples([('gen',) + col if isinstance(col, tuple) else ('gen', col) for col in dfs["mcnu"].columns])
    dfs["mcnu"].columns = pd.MultiIndex.from_tuples([
        col + ('',) * (6 - len(col)) for col in dfs["mcnu"].columns
    ])
    dfs["evt"] = ph.multicol_merge(dfs["evt"].reset_index(), dfs["mcnu"].reset_index(),
                                                left_on=[('__ntuple', '', '', '', '', ''), ('entry', '', '', '', '', ''), ('slc','tmatch', 'idx', '', '', '')],
                                                right_on=[('__ntuple', '', '', '', '', ''), ('entry', '', '', '', '', ''), ('rec.mc.nu..index', '','', '', '', '')], 
                                                how="left") ## -- save all slices
    dfs["evt"] = dfs["evt"].set_index(["__ntuple", "entry", "rec.slc..index", "rec.slc.reco.pfp..index"], verify_integrity=True)
    dfs["evt"].loc[dfs["evt"][('gen', 'nuint_categ', '', '', '', '')].isna(), [('gen', 'nuint_categ', '', '', '', '')]] = -2

def bestPlanePID(evt_df):

    evt_df_0 = evt_df[evt_df.pfp.trk.bestplane == 0]
    evt_df_1 = evt_df[evt_df.pfp.trk.bestplane == 1]
    evt_df_2 = evt_df[evt_df.pfp.trk.bestplane == 2]

    if(len(evt_df_0) + len(evt_df_1) + len(evt_df_2) != len(evt_df)):
        print("Dataframe sizes don't match!")
        return evt_df

    evt_df_0 = ph.multicol_add(evt_df_0, (evt_df_0['pfp']['trk']['chi2pid']['I0']['chi2_deuteron_new']).rename(('pfp','trk','chi2pid','bestPlane','chi2_deuteron_new','')))
    evt_df_0 = ph.multicol_add(evt_df_0, (evt_df_0['pfp']['trk']['chi2pid']['I0']['chi2_muon']).rename(('pfp','trk','chi2pid','bestPlane','chi2_muon','')))
    evt_df_0 = ph.multicol_add(evt_df_0, (evt_df_0['pfp']['trk']['chi2pid']['I0']['chi2_proton']).rename(('pfp','trk','chi2pid','bestPlane','chi2_proton','')))
    evt_df_0 = ph.multicol_add(evt_df_0, (evt_df_0['pfp']['trk']['chi2pid']['I0']['pida']).rename(('pfp','trk','chi2pid','bestPlane','pida','')))
    evt_df_0 = ph.multicol_add(evt_df_0, (evt_df_0['pfp']['trk']['calo']['I0']['nhit']).rename(('pfp','trk','chi2pid','bestPlane','nhit','')))

    evt_df_1 = ph.multicol_add(evt_df_1, (evt_df_1['pfp']['trk']['chi2pid']['I1']['chi2_deuteron_new']).rename(('pfp','trk','chi2pid','bestPlane','chi2_deuteron_new','')))
    evt_df_1 = ph.multicol_add(evt_df_1, (evt_df_1['pfp']['trk']['chi2pid']['I1']['chi2_muon']).rename(('pfp','trk','chi2pid','bestPlane','chi2_muon','')))
    evt_df_1 = ph.multicol_add(evt_df_1, (evt_df_1['pfp']['trk']['chi2pid']['I1']['chi2_proton']).rename(('pfp','trk','chi2pid','bestPlane','chi2_proton','')))
    evt_df_1 = ph.multicol_add(evt_df_1, (evt_df_1['pfp']['trk']['chi2pid']['I1']['pida']).rename(('pfp','trk','chi2pid','bestPlane','pida','')))
    evt_df_1 = ph.multicol_add(evt_df_1, (evt_df_1['pfp']['trk']['calo']['I1']['nhit']).rename(('pfp','trk','chi2pid','bestPlane','nhit','')))

    evt_df_2 = ph.multicol_add(evt_df_2, (evt_df_2['pfp']['trk']['chi2pid']['I2']['chi2_deuteron_new']).rename(('pfp','trk','chi2pid','bestPlane','chi2_deuteron_new','')))
    evt_df_2 = ph.multicol_add(evt_df_2, (evt_df_2['pfp']['trk']['chi2pid']['I2']['chi2_muon']).rename(('pfp','trk','chi2pid','bestPlane','chi2_muon','')))
    evt_df_2 = ph.multicol_add(evt_df_2, (evt_df_2['pfp']['trk']['chi2pid']['I2']['chi2_proton']).rename(('pfp','trk','chi2pid','bestPlane','chi2_proton','')))
    evt_df_2 = ph.multicol_add(evt_df_2, (evt_df_2['pfp']['trk']['chi2pid']['I2']['pida']).rename(('pfp','trk','chi2pid','bestPlane','pida','')))
    evt_df_2 = ph.multicol_add(evt_df_2, (evt_df_2['pfp']['trk']['calo']['I2']['nhit']).rename(('pfp','trk','chi2pid','bestPlane','nhit','')))

    evt_df = pd.concat([evt_df_0, evt_df_1])
    evt_df = pd.concat([evt_df, evt_df_2])

    return evt_df

pdg_list = [13, 1000010020, 2212, 1000010030, 1000020030, 1000020040, 2112, 211, 111, 11, 999]
pdg_list_long = [13, 1000010020, 2212, 1000010030, 1000020030, 1000020040, 2112, 211, 111, 11, -70, 1000009937, 2129, 1000009947, 1000019947, 1000019957, 2029, 128, 28, -72, 999]
pdg_labels = ["Muon", "Deuteron", "Proton", "Triton", "He3", "Alpha", "Neutron", "Pi+-", "Pi0", "e-", "Offbeam"]
pdg_colors = [
          #'#d62728',  # Red            
          #'#1f77b4',  # Blue
          #'#ff7f0e',  # Orange
          #'#2ca02c',  # Green
          #'#17becf',  # Teal
          #'#9467bd',  # Purple
          #'#8c564b',  # Brown
          #'#e377c2',  # Pink
          #'#7f7f7f',  # Gray
          #'#bcbd22',  # Yellow-green
          #'#FFD700']  # Gold

          '#004d40', 
          '#440099',            
          '#ff9664',
          '#550000',
          '#ff6371', 
          '#2e085d',
          '#ffc107',
          '#9c6ed6', 
          '#2ca02c',
          '#00bbcc',         
          '#e7004c',
           
          #'#e7004c', 
          #'#004d40', 
          #'#00bbcc',  
          #'#2ca02c',  
          #'#9c6ed6',  
          #'#ffc107',  
          #'#2e085d',  
          #'#ff6371',  
          #'#550000',
          #'#ff9664',
          #'#440099',
          #'#3f3f3f',
          #'#7f7f7f'
          ]

pdg_labels_long = ["Muon", "Deuteron", "Proton", "Triton", "He3", "Alpha", "Neutron", "Pi+-", "Pi0", "e-", "Muon", "Deuteron", "Proton", "Triton", "He3", "Alpha", "Neutron", "Pi+-", "Pi0", "e-", "Offbeam"]
pdg_colors_long = [
          '#004d40', 
          '#440099',            
          '#ff9664',
          #'#550000',
          '#ff6371', 
          '#2e085d',
          '#ffc107',
          '#9c6ed6', 
          '#2ca02c',
          '#00bbcc',         
          '#e7004c',
            #'#550000',
          '#004d40', 
          '#440099',            
          '#ff9664',
          #'#550000',
          '#ff6371', 
          '#2e085d',
          '#ffc107',
          '#9c6ed6', 
          '#2ca02c',
          '#00bbcc',         
          '#e7004c',
            #'#550000',
            '#7f7f7f']
hatches_long = ["", "", "", "", "", "", "", "", "", "","....", "....", "....", "...." ,"....", "....", "....","....","....","....", "...."]
pdg_to_color = dict(zip(pdg_list, pdg_colors))
sample_str = "v10_14_02_05"

def draw_data_mc_stacked_hist_per_particle(var_mc, var_offbeam_data, intime_gate_scale, mc_pot_scale, target_pot, is_logx, is_logy,
                           title_x, title_y, x_min, x_max, nbins, outname,
                           data_overlay=False, var_data=[], draw_density=False, vline = None):
    
    ## Define the output figure to have two pads
    fig = plt.figure(figsize=(8, 8), dpi=100)
    gs = gridspec.GridSpec(2, 1, height_ratios=[5, 1], hspace=0.10)
    ax_main = fig.add_subplot(gs[0])
    ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)
    
    if is_logx:
        ax_main.set_xscale('log')
        ax_ratio.set_xscale('log')        
    if is_logy:
        ax_main.set_yscale('log')


    ax_main.set_xlabel("")  # Only bottom has x-label
    ax_main.set_ylabel(title_y, fontsize = 14)

    ax_ratio.axhline(1.0, color='red', linestyle='--', linewidth=1)
    ax_ratio.set_ylabel("Data/MC", fontsize=14)
    ax_ratio.set_xlabel(title_x, fontsize=14)
    ax_ratio.set_ylim(0.5, 1.5)
    ax_ratio.tick_params(width=2, length=6, labelsize = "12")
    for spine in ax_ratio.spines.values():
        spine.set_linewidth(2)

    plt.setp(ax_main.get_xticklabels(), visible=False)

    ## Defind binning
    if is_logx:
        bins = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bins = np.linspace(x_min, x_max, nbins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

    ## Define data for MC
    all_mc_data = var_mc + var_offbeam_data
    all_weights = (
        [np.ones_like(data) * mc_pot_scale for data in var_mc] + 
        [np.ones_like(data) * intime_gate_scale for data in var_offbeam_data]
    )
    each_mc_hist_data = [np.histogram(data, bins=bins, weights=w)[0] for data, w in zip(all_mc_data, all_weights)]
    total_mc = np.sum(each_mc_hist_data, axis=0)

    ## Plot stacked MC
    hist_data, bins, _ = ax_main.hist(all_mc_data,
                                      bins=bins,
                                      weights=all_weights,
                                      stacked=True,
                                      color=pdg_colors,
                                      label=pdg_labels,
                                      edgecolor='none',
                                      linewidth=0,
                                      density=draw_density,
                                      histtype='stepfilled')

    max_y = np.max(total_mc)

    ## Plot MC stat error box
    each_mc_hist_data = []
    each_mc_hist_err2 = []  # sum of squared weights for error

    for data, w in zip(all_mc_data, all_weights):
        hist_vals, _ = np.histogram(data, bins=bins, weights=w)
        hist_err2, _ = np.histogram(data, bins=bins, weights=np.square(w))
        each_mc_hist_data.append(hist_vals)
        each_mc_hist_err2.append(hist_err2)

    total_mc = np.sum(each_mc_hist_data, axis=0)
    total_mc_err2 = np.sum(each_mc_hist_err2, axis=0)
    mc_stat_err = np.sqrt(total_mc_err2)
    #mc_stat_err = np.sqrt(total_mc)

    ax_main.bar(
       bin_centers,
        2 * mc_stat_err,
        width=np.diff(bins),
        bottom=total_mc - mc_stat_err,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ax_main.tick_params(width=2, length=10, labelsize = "12")
    for spine in ax_main.spines.values():
        spine.set_linewidth(2)

    ## Draw Ratio error bar
    mc_stat_err_ratio = mc_stat_err / total_mc
    mc_content_ratio = total_mc / total_mc
    mc_stat_err_ratio = np.nan_to_num(mc_stat_err_ratio, nan=0.)
    mc_content_ratio = np.nan_to_num(mc_content_ratio, nan=-999.)
    ax_ratio.bar(
        bin_centers,
        2*mc_stat_err_ratio,
        width=np.diff(bins),
        bottom=mc_content_ratio - mc_stat_err_ratio,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ## Draw data too
    if data_overlay:
        ax_main.set_ylabel("Particles (POT = %.2e)" % target_pot,  fontsize=14)
        if draw_density:
            ax_main.set_ylabel("A.U.",  fontsize=14)

        ## Define data histogram
        counts, _ = np.histogram(var_data, bins=bins)

        bin_widths = np.diff(bins)
        total_data = np.sum(counts)
        norm_counts = counts
        data_eylow, data_eyhigh = sh.return_data_stat_err(counts)

        if draw_density:
            norm_counts = counts / (total_data * bin_widths)
            data_eylow = data_eylow / (total_data * bin_widths) if total_data > 0 else np.zeros_like(counts)
            data_eyhigh = data_eyhigh / (total_data * bin_widths) if total_data > 0 else np.zeros_like(counts)

        errors = data_eylow + data_eyhigh
        
        ## Plot data points on main histogram
        #ax_main.errorbar(bin_centers, norm_counts, yerr=errors,
        #                 fmt='o', color='black', label='Data',
        #                 markersize=5, capsize=3, linewidth=1.5)
        
        ax_main.errorbar(bin_centers, norm_counts,
                 yerr=np.vstack((data_eylow, data_eyhigh)),
                 fmt='o', color='black', label='Data',
                 markersize=5, capsize=3, linewidth=1.5)
        
        max_y_data = np.max(norm_counts + data_eyhigh)
        #print("max_y: %f" %(max_y))
        #print("max_y_data: %f" %(max_y_data))
        max_y = max(max_y, max_y_data)
        #print("max_y: %f" %(max_y))

        ## Make data/mc ratio plot
        data_ratio = norm_counts / total_mc
        data_ratio_eylow = data_eylow / total_mc
        data_ratio_eyhigh = data_eyhigh / total_mc
        data_ratio = np.nan_to_num(data_ratio, nan=-999.)
        data_ratio_eylow = np.nan_to_num(data_ratio_eylow, nan=0.)
        data_ratio_eyhigh = np.nan_to_num(data_ratio_eyhigh, nan=0.)
        
        #data_ratio_errors = data_ratio_eylow + data_ratio_eyhigh
        #ax_ratio.errorbar(bin_centers, data_ratio, yerr=data_ratio_errors,
        #                 fmt='o', color='black', label='Data',
        #                 markersize=5, capsize=3, linewidth=1.5)

        ax_ratio.errorbar(bin_centers, data_ratio,
                  yerr=np.vstack((data_ratio_eylow, data_ratio_eyhigh)),
                  fmt='o', color='black', label='Data',
                  markersize=5, capsize=3, linewidth=1.5)

    ## Set ax_main axes variables
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(0.0, max_y * 1.5)
    if is_logy:
        ax_main.set_ylim(0.1, max_y * 600)
    
    # Legend with fractions
    accum_sum = [np.sum(data) for data in hist_data]
    accum_sum = [0.] + accum_sum
    total_sum = accum_sum[-1]
    individual_sums = [accum_sum[i + 1] - accum_sum[i] for i in range(len(accum_sum) - 1)]
    fractions = [(count / total_sum) * 100 for count in individual_sums]
    legend_labels = [f"{label} ({frac:.1f}%)" for label, frac in zip(pdg_labels[::-1], fractions[::-1])]
    if data_overlay:
        if draw_density:
            legend_labels.append("Data")
        else:
            legend_labels.append(f"Total MC Stat. Unc. ({total_sum:.0f})")
            legend_labels.append(f"Data ({total_data:.0f})")
            #legend_labels.append(f"Data ({total_data:.0f})")
    ax_main.legend(legend_labels, loc='upper left', fontsize=10, frameon=False, ncol=3, bbox_to_anchor=(0.04, 0.98))

    legend_labels_ratio = ["y=1", "MC (Stat. Only)", "Data/MC"]
    ax_ratio.legend(legend_labels_ratio, loc='upper left', fontsize=10, frameon=False, ncol=3, bbox_to_anchor=(0.05, 0.98))


    ax_main.text(0.00, 1.02, "SBND " + sample_str + ", Preliminary",
                 transform=ax_main.transAxes, fontsize=14, fontweight='bold')

    y_lo, y_hi = ax_main.get_ylim()
    if(vline is not None):
        ax_main.vlines(vline, y_lo, y_hi, color = "black", linestyles = "dashed")

    y_lo, y_hi = ax_ratio.get_ylim()
    if(vline is not None):
        ax_ratio.vlines(vline, y_lo, y_hi, color = "black", linestyles = "dashed")

    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.show()
    plt.close()

def draw_mc_data_shape_comp_per_particle(mc_bnb_cosmic_df, data_offbeam_df, intime_gate_scale, data_df, mc_pot_scale, total_pot, column, x_title, y_title, x_min, x_max, n_bins, out_name, is_logx = False, is_logy = False, vline = None):
    pdg_col = ('pfp', 'trk', 'truth', 'p', 'pdg','')

    mc_bnb_cosmic_df_per_particle = mc_bnb_cosmic_df.groupby([('FileIndex'),('__ntuple'), ('entry'), ('rec.slc..index'), ('rec.slc.reco.pfp..index')])[[column, pdg_col]].first()
    data_offbeam_df_per_particle = data_offbeam_df.groupby([('__ntuple'), ('entry'), ('rec.slc..index'), ('rec.slc.reco.pfp..index')])[[column, pdg_col]].first()

    data_df_per_particle = data_df.groupby([('__ntuple'), ('entry'), ('rec.slc..index'), ('rec.slc.reco.pfp..index')])[[column]].first()

    pdg_list_mc = [m for m in pdg_list if (m != 999)]
    var_mc_bnb_cosmic = [mc_bnb_cosmic_df_per_particle[mc_bnb_cosmic_df_per_particle[pdg_col] == pdg][column]for pdg in pdg_list_mc]
    var_data_offbeam = [data_offbeam_df_per_particle[data_offbeam_df_per_particle[pdg_col] == 999][column]]
    var_data = data_df_per_particle[column]
    draw_data_mc_stacked_hist_per_particle(var_mc_bnb_cosmic, var_data_offbeam, intime_gate_scale, mc_pot_scale, total_pot, is_logx, is_logy, x_title, y_title, x_min, x_max, n_bins, out_name, True, var_data, False, vline)

def draw_reco_stacked_hist_per_particle(var_mc, is_logx, is_logy,
                           title_x, title_y, x_min, x_max, nbins, outname, pot_scale, draw_density=False, vline = None):
    
    fig, ax_main = plt.subplots(figsize=(8, 5))
    
    if is_logx:
        ax_main.set_xscale('log')     
    if is_logy:
        ax_main.set_yscale('log')


    ax_main.set_xlabel(title_x, fontsize=14)
    ax_main.set_ylabel(title_y, fontsize = 14)

    ## Defind binning
    if is_logx:
        bins = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bins = np.linspace(x_min, x_max, nbins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

    ## Define data for MC
    all_mc_data = var_mc
    all_weights = (
        [np.ones_like(data) * pot_scale for data in var_mc]
    )
    each_mc_hist_data = [np.histogram(data, bins=bins, weights=w)[0] for data, w in zip(all_mc_data, all_weights)]
    total_mc = np.sum(each_mc_hist_data, axis=0)

    ## Plot stacked MC
    hist_data, bins, _ = ax_main.hist(all_mc_data,
                                      bins=bins,
                                      weights=all_weights,
                                      stacked=True,
                                      color=pdg_colors,
                                      label=pdg_labels,
                                      edgecolor='none',
                                      linewidth=0,
                                      density=draw_density,
                                      histtype='stepfilled')

    max_y = np.max(total_mc)

    ## Plot MC stat error box
    each_mc_hist_data = []
    each_mc_hist_err2 = []  # sum of squared weights for error

    for data, w in zip(all_mc_data, all_weights):
        hist_vals, _ = np.histogram(data, bins=bins, weights=w)
        hist_err2, _ = np.histogram(data, bins=bins, weights=np.square(w))
        each_mc_hist_data.append(hist_vals)
        each_mc_hist_err2.append(hist_err2)

    total_mc = np.sum(each_mc_hist_data, axis=0)
    total_mc_err2 = np.sum(each_mc_hist_err2, axis=0)
    mc_stat_err = np.sqrt(total_mc_err2)
    #mc_stat_err = np.sqrt(total_mc)

    ax_main.bar(
       bin_centers,
        2 * mc_stat_err,
        width=np.diff(bins),
        bottom=total_mc - mc_stat_err,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ax_main.tick_params(width=2, length=10, labelsize = "12")
    for spine in ax_main.spines.values():
        spine.set_linewidth(2)

    ## Draw Ratio error bar
    mc_stat_err_ratio = mc_stat_err / total_mc
    mc_content_ratio = total_mc / total_mc
    mc_stat_err_ratio = np.nan_to_num(mc_stat_err_ratio, nan=0.)
    mc_content_ratio = np.nan_to_num(mc_content_ratio, nan=-999.)

    ## Set ax_main axes variables
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(0.0, max_y * 1.5)
    if is_logy:
        ax_main.set_ylim(0.1, max_y * 600)
    
    # Legend with fractions
    accum_sum = [np.sum(data) for data in hist_data]
    accum_sum = [0.] + accum_sum
    total_sum = accum_sum[-1]
    individual_sums = [accum_sum[i + 1] - accum_sum[i] for i in range(len(accum_sum) - 1)]
    fractions = [(count / total_sum) * 100 for count in individual_sums]
    legend_labels = [f"{label} ({frac:.1f}%)" for label, frac in zip(pdg_labels[::-1], fractions[::-1])]
    ax_main.legend(legend_labels, loc='upper left', fontsize=9, frameon=False, ncol=3, bbox_to_anchor=(0.04, 0.98))

    legend_labels_ratio = ["y=1", "MC (Stat. Only)", "Data/MC"]


    ax_main.text(0.00, 1.02, "SBND " + sample_str + ", Preliminary",
                 transform=ax_main.transAxes, fontsize=14, fontweight='bold')

    y_lo, y_hi = ax_main.get_ylim()
    if(vline is not None):
        ax_main.vlines(vline, y_lo, y_hi, color = "black", linestyles = "dashed")

    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.show()
    plt.close()

def draw_mc_shape_comp_per_particle(mc_genie_incl_df, column, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, is_logx = False, is_logy = False, vline = None):
    pdg_col = ('pfp', 'trk', 'truth', 'p', 'pdg','')

    mc_genie_incl_df_per_particle = mc_genie_incl_df.groupby([('FileIndex'),('__ntuple'), ('entry'), ('rec.slc..index'), ('rec.slc.reco.pfp..index')])[[column, pdg_col]].first()
    
    pdg_list_mc = [m for m in pdg_list]
    var_mc_genie_incl = [mc_genie_incl_df_per_particle[mc_genie_incl_df_per_particle[pdg_col] == pdg][column]for pdg in pdg_list_mc]
    
    draw_reco_stacked_hist_per_particle(var_mc_genie_incl, is_logx, is_logy, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, False, vline = None)

def draw_reco_stacked_hist_per_primary_particle(var_mc, is_logx, is_logy,
                           title_x, title_y, x_min, x_max, nbins, outname, pot_scale, draw_density=False, vline = None):
    
    fig, ax_main = plt.subplots(figsize=(8, 5))
    
    if is_logx:
        ax_main.set_xscale('log')
    if is_logy:
        ax_main.set_yscale('log')


    ax_main.set_xlabel("")  # Only bottom has x-label
    ax_main.set_ylabel(title_y, fontsize = 14)
    ax_main.set_xlabel(title_x, fontsize=14)

    ## Defind binning
    if is_logx:
        bins = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bins = np.linspace(x_min, x_max, nbins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

    ## Define data for MC
    all_mc_data = var_mc
    all_weights = (
        [np.ones_like(data) * pot_scale for data in var_mc]
    )
    each_mc_hist_data = [np.histogram(data, bins=bins, weights=w)[0] for data, w in zip(all_mc_data, all_weights)]
    total_mc = np.sum(each_mc_hist_data, axis=0)

    ## Plot stacked MC
    hist_data, bins, _ = ax_main.hist(all_mc_data,
                                      bins=bins,
                                      weights=all_weights,
                                      stacked=True,
                                      hatch=hatches_long,
                                      color=pdg_colors_long,
                                      label=pdg_labels_long,
                                      #edgecolor='none',
                                      #linewidth=0,
                                      density=draw_density,
                                      histtype='stepfilled')

    max_y = np.max(total_mc)

    ## Plot MC stat error box
    each_mc_hist_data = []
    each_mc_hist_err2 = []  # sum of squared weights for error

    for data, w in zip(all_mc_data, all_weights):
        hist_vals, _ = np.histogram(data, bins=bins, weights=w)
        hist_err2, _ = np.histogram(data, bins=bins, weights=np.square(w))
        each_mc_hist_data.append(hist_vals)
        each_mc_hist_err2.append(hist_err2)

    total_mc = np.sum(each_mc_hist_data, axis=0)
    total_mc_err2 = np.sum(each_mc_hist_err2, axis=0)
    mc_stat_err = np.sqrt(total_mc_err2)
    #mc_stat_err = np.sqrt(total_mc)

    ax_main.bar(
       bin_centers,
        2 * mc_stat_err,
        width=np.diff(bins),
        bottom=total_mc - mc_stat_err,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ax_main.tick_params(width=2, length=10, labelsize = "12")
    for spine in ax_main.spines.values():
        spine.set_linewidth(2)

    ## Draw Ratio error bar
    mc_stat_err_ratio = mc_stat_err / total_mc
    mc_content_ratio = total_mc / total_mc
    mc_stat_err_ratio = np.nan_to_num(mc_stat_err_ratio, nan=0.)
    mc_content_ratio = np.nan_to_num(mc_content_ratio, nan=-999.)

    ## Set ax_main axes variables
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(0.0, max_y * 1.5)
    if is_logy:
        ax_main.set_ylim(0.1, max_y * 600)
    
    # Legend with fractions
    accum_sum = [np.sum(data) for data in hist_data]
    accum_sum = [0.] + accum_sum
    total_sum = accum_sum[-1]
    individual_sums = [accum_sum[i + 1] - accum_sum[i] for i in range(len(accum_sum) - 1)]
    fractions = [(count / total_sum) * 100 for count in individual_sums]
    legend_labels = [f"{label} ({frac:.1f}%)" for label, frac in zip(pdg_labels_long[::-1], fractions[::-1])]
    ax_main.legend(legend_labels, loc='upper left', fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(0.04, 0.98))

    legend_labels_ratio = ["y=1", "MC (Stat. Only)", "Data/MC"]

    y_lo, y_hi = ax_main.get_ylim()
    if(vline is not None):
        ax_main.vlines(vline, y_lo, y_hi, color = "black", linestyles = "dashed")


    ax_main.text(0.00, 1.02, "SBND " + sample_str + ", Preliminary",
                 transform=ax_main.transAxes, fontsize=14, fontweight='bold')

    y_lo, y_hi = ax_main.get_ylim()
    if(vline is not None):
        ax_main.vlines(vline, y_lo, y_hi, color = "black", linestyles = "dashed")

    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.show()
    plt.close()

def draw_mc_shape_comp_per_primary_particle(mc_genie_incl_df, column, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, is_logx = False, is_logy = False, vline = None):
    pdg_col = ('pfp', 'trk', 'truth', 'p', 'pdg_primCoded','')

    mc_genie_incl_df_per_particle = mc_genie_incl_df.groupby([('FileIndex'),('__ntuple'), ('entry'), ('rec.slc..index'), ('rec.slc.reco.pfp..index')])[[column, pdg_col]].first()
    
    pdg_list_mc = [m for m in pdg_list_long]
    var_mc_genie_incl = [mc_genie_incl_df_per_particle[mc_genie_incl_df_per_particle[pdg_col] == pdg][column]for pdg in pdg_list_mc]
    
    draw_reco_stacked_hist_per_primary_particle(var_mc_genie_incl, is_logx, is_logy, x_title, y_title, x_min, x_max, n_bins, out_name, pot_scale, False, vline)

def find_duplicate_run_evt_combinations(df):
    """
    Given a DataFrame with a MultiIndex of (__ntuple, entry), find all rows
    where (run, evt) combinations are duplicated.

    Parameters:
        df (pd.DataFrame): Input DataFrame with MultiIndex and columns 'run' and 'evt'.

    Returns:
        pd.DataFrame: Filtered DataFrame containing only duplicated (run, evt) combinations,
                      including the original (__ntuple, entry) indices.
    """
    # Reset index to access MultiIndex as columns
    df_reset = df.reset_index()

    # Find duplicated (run, evt) combinations
    dup_mask = df_reset.duplicated(subset=['run', 'subrun', 'evt'], keep=False)

    # Extract duplicates
    duplicates = df_reset[dup_mask]

    # Sort for readability
    duplicates_sorted = duplicates.sort_values(by=['run', 'subrun', 'evt'])

    #return duplicates_sorted[['__ntuple', 'entry', 'run', 'subrun', 'evt']]

    print(duplicates_sorted[['__ntuple', 'entry', 'run', 'subrun', 'evt']])
    #return duplicates_sorted[['__ntuple', 'entry', 'run', 'subrun', 'evt']]

def plot_duplicate_run_subrun_evt_distribution(df, title=""):
    """
    Computes and plots the distribution of how many times each (run, subrun, evt) combination appears.

    Parameters:
        df (pd.DataFrame): Input DataFrame with MultiIndex (__ntuple, entry)
                           and columns including 'run', 'subrun', and 'evt'.
        title (str): Title for the plot (optional).
    
    Returns:
        pd.Series: Duplication count distribution 
                   (index = count, value = number of (run, subrun, evt) with that count)
    """
    # Reset index to work with columns
    df_reset = df.reset_index()

    # Count occurrences of each (run, subrun, evt)
    combo_counts = df_reset.groupby(['run', 'subrun', 'evt']).size()

    # Get distribution of these counts
    distribution = combo_counts.value_counts().sort_index()

    # Plotting
    plt.figure(figsize=(8, 5))
    distribution.plot(kind='bar', log=True)
    plt.xlabel('Number of times (run, subrun, evt) appears')
    plt.ylabel('Entries (spills)')
    plt.title(title)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def filter_unique_events(df):
    # If your index includes '__ntuple' and 'entry', reset to access them as columns
    df_reset = df.reset_index()

    # Find duplicated (run, subrun, evt) — keep=False marks *all* occurrences as duplicates
    dup_mask = df_reset.duplicated(subset=['run', 'subrun', 'evt'], keep=False)

    # Keep only rows that are NOT duplicated
    unique_df = df_reset[~dup_mask]

    # Optional: set index back if needed
    return unique_df.set_index(df.index.names)

def filter_using_hdr(df, hdrdf):
    allowed_keys = set(hdrdf.index)

    ntuples = df.index.get_level_values('__ntuple').to_numpy()
    entries = df.index.get_level_values('entry').to_numpy()
    keys = np.column_stack((ntuples, entries))

    # Create mask using list comprehension (faster than pure zip for large data)
    mask = [(nt, en) in allowed_keys for nt, en in keys]

    return df[mask]

def draw_data_mc_stacked_hist(var_mc, var_offbeam_data, intime_gate_scale, mc_pot_scale, target_pot, is_logx, is_logy,
                           title_x, title_y, x_min, x_max, nbins, outname,
                           data_overlay=False, var_data=[], draw_density=False):
    
    ## Define the output figure to have two pads
    fig = plt.figure(figsize=(8, 8), dpi=100)
    gs = gridspec.GridSpec(2, 1, height_ratios=[5, 1], hspace=0.10)
    ax_main = fig.add_subplot(gs[0])
    ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)
    
    if is_logx:
        ax_main.set_xscale('log')
        ax_ratio.set_xscale('log')        
    if is_logy:
        ax_main.set_yscale('log')


    ax_main.set_xlabel("")  # Only bottom has x-label
    ax_main.set_ylabel(title_y, fontsize = 14)

    ax_ratio.axhline(1.0, color='red', linestyle='--', linewidth=1)
    ax_ratio.set_ylabel("Data/MC", fontsize=14)
    ax_ratio.set_xlabel(title_x, fontsize=14)
    ax_ratio.set_ylim(0.5, 1.5)
    ax_ratio.tick_params(width=2, length=6, labelsize = "12")
    for spine in ax_ratio.spines.values():
        spine.set_linewidth(2)

    plt.setp(ax_main.get_xticklabels(), visible=False)

    ## Defind binning
    if is_logx:
        bins = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bins = np.linspace(x_min, x_max, nbins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

    ## Define data for MC
    all_mc_data = var_mc + var_offbeam_data
    all_weights = (
        [np.ones_like(data) * mc_pot_scale for data in var_mc] + 
        [np.ones_like(data) * intime_gate_scale for data in var_offbeam_data]
    )
    each_mc_hist_data = [np.histogram(data, bins=bins, weights=w)[0] for data, w in zip(all_mc_data, all_weights)]
    total_mc = np.sum(each_mc_hist_data, axis=0)

    ## Plot stacked MC
    hist_data, bins, _ = ax_main.hist(all_mc_data,
                                      bins=bins,
                                      weights=all_weights,
                                      stacked=True,
                                      color=colors,
                                      label=mode_labels,
                                      edgecolor='none',
                                      linewidth=0,
                                      density=draw_density,
                                      histtype='stepfilled')

    max_y = np.max(total_mc)

    ## Plot MC stat error box
    each_mc_hist_data = []
    each_mc_hist_err2 = []  # sum of squared weights for error

    for data, w in zip(all_mc_data, all_weights):
        hist_vals, _ = np.histogram(data, bins=bins, weights=w)
        hist_err2, _ = np.histogram(data, bins=bins, weights=np.square(w))
        each_mc_hist_data.append(hist_vals)
        each_mc_hist_err2.append(hist_err2)

    total_mc = np.sum(each_mc_hist_data, axis=0)
    total_mc_err2 = np.sum(each_mc_hist_err2, axis=0)
    mc_stat_err = np.sqrt(total_mc_err2)
    #mc_stat_err = np.sqrt(total_mc)

    ax_main.bar(
       bin_centers,
        2 * mc_stat_err,
        width=np.diff(bins),
        bottom=total_mc - mc_stat_err,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ax_main.tick_params(width=2, length=10, labelsize = "12")
    for spine in ax_main.spines.values():
        spine.set_linewidth(2)

    ## Draw Ratio error bar
    mc_stat_err_ratio = mc_stat_err / total_mc
    mc_content_ratio = total_mc / total_mc
    mc_stat_err_ratio = np.nan_to_num(mc_stat_err_ratio, nan=0.)
    mc_content_ratio = np.nan_to_num(mc_content_ratio, nan=-999.)
    ax_ratio.bar(
        bin_centers,
        2*mc_stat_err_ratio,
        width=np.diff(bins),
        bottom=mc_content_ratio - mc_stat_err_ratio,
        facecolor='none',             # transparent fill
        edgecolor='black',            # outline color of the hatching
        hatch='xxxx',                 # hatch pattern similar to ROOT's 3004
        linewidth=0.0,
        label='MC Stat. Unc.'
    )

    ## Draw data too
    if data_overlay:
        ax_main.set_ylabel("Events (POT = %.2e)" % target_pot, fontsize = 14)
        if draw_density:
            ax_main.set_ylabel("A.U.", fontsize = 14)

        ## Define data histogram
        counts, _ = np.histogram(var_data, bins=bins)

        bin_widths = np.diff(bins)
        total_data = np.sum(counts)
        norm_counts = counts
        data_eylow, data_eyhigh = sh.return_data_stat_err(counts)

        if draw_density:
            norm_counts = counts / (total_data * bin_widths)
            data_eylow = data_eylow / (total_data * bin_widths) if total_data > 0 else np.zeros_like(counts)
            data_eyhigh = data_eyhigh / (total_data * bin_widths) if total_data > 0 else np.zeros_like(counts)

        errors = data_eylow + data_eyhigh
        
        ## Plot data points on main histogram
        #ax_main.errorbar(bin_centers, norm_counts, yerr=errors,
        #                 fmt='o', color='black', label='Data',
        #                 markersize=5, capsize=3, linewidth=1.5)
        
        ax_main.errorbar(bin_centers, norm_counts,
                 yerr=np.vstack((data_eylow, data_eyhigh)),
                 fmt='o', color='black', label='Data',
                 markersize=5, capsize=3, linewidth=1.5)
        
        max_y_data = np.max(norm_counts + data_eyhigh)
        #print("max_y: %f" %(max_y))
        #print("max_y_data: %f" %(max_y_data))
        max_y = max(max_y, max_y_data)
        #print("max_y: %f" %(max_y))

        ## Make data/mc ratio plot
        data_ratio = norm_counts / total_mc
        data_ratio_eylow = data_eylow / total_mc
        data_ratio_eyhigh = data_eyhigh / total_mc
        data_ratio = np.nan_to_num(data_ratio, nan=-999.)
        data_ratio_eylow = np.nan_to_num(data_ratio_eylow, nan=0.)
        data_ratio_eyhigh = np.nan_to_num(data_ratio_eyhigh, nan=0.)
        
        #data_ratio_errors = data_ratio_eylow + data_ratio_eyhigh
        #ax_ratio.errorbar(bin_centers, data_ratio, yerr=data_ratio_errors,
        #                 fmt='o', color='black', label='Data',
        #                 markersize=5, capsize=3, linewidth=1.5)

        ax_ratio.errorbar(bin_centers, data_ratio,
                  yerr=np.vstack((data_ratio_eylow, data_ratio_eyhigh)),
                  fmt='o', color='black', label='Data',
                  markersize=5, capsize=3, linewidth=1.5)

    ## Set ax_main axes variables
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(0.0, max_y * 1.5)
    if is_logy:
        ax_main.set_ylim(0.1, max_y * 600)
    
    # Legend with fractions
    accum_sum = [np.sum(data) for data in hist_data]
    accum_sum = [0.] + accum_sum
    total_sum = accum_sum[-1]
    individual_sums = [accum_sum[i + 1] - accum_sum[i] for i in range(len(accum_sum) - 1)]
    fractions = [(count / total_sum) * 100 for count in individual_sums]
    legend_labels = [f"{label} ({frac:.1f}%)" for label, frac in zip(mode_labels[::-1], fractions[::-1])]
    if data_overlay:
        if draw_density:
            legend_labels.append("Data")
        else:
            legend_labels.append(f"Total MC Stat. Unc. ({total_sum:.0f})")
            legend_labels.append(f"Data ({total_data:.0f})")
            #legend_labels.append(f"Data ({total_data:.0f})")
    ax_main.legend(legend_labels, loc='upper left', fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(0.04, 0.98))

    legend_labels_ratio = ["y=1", "MC (Stat. Only)", "Data/MC"]
    ax_ratio.legend(legend_labels_ratio, loc='upper left', fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(0.05, 0.98))


    ax_main.text(0.00, 1.02, "SBND " + sample_str + ", Preliminary",
                 transform=ax_main.transAxes, fontsize=14, fontweight='bold')

    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.show()
    plt.close()

def draw_mc_data_shape_comp_per_slc(mc_bnb_cosmic_df, data_offbeam_df, intime_gate_scale, data_df, mc_pot_scale, total_pot, column, x_title, y_title, x_min, x_max, n_bins, out_name, is_logx = False, is_logy = False):
    nuint_categ_col = ('gen', 'nuint_categ', '', '', '', '')

    mc_bnb_cosmic_df_per_slc = mc_bnb_cosmic_df.groupby([('FileIndex'),('__ntuple'), ('entry'), ('rec.slc..index')])[[column, nuint_categ_col]].first()

    data_df_per_slc = data_df.groupby([('__ntuple'), ('entry'), ('rec.slc..index')])[[column]].first()
    data_offbeam_df_per_slc = data_offbeam_df.groupby([('__ntuple'), ('entry'), ('rec.slc..index')])[[column, nuint_categ_col]].first()

    mode_list_mc = [m for m in mode_list if ((m != -3) and (m != -4))]
    var_mc_bnb_cosmic = [mc_bnb_cosmic_df_per_slc[mc_bnb_cosmic_df_per_slc[nuint_categ_col] == mode][column]for mode in mode_list_mc]
    var_data_offbeam = [data_offbeam_df_per_slc[data_offbeam_df_per_slc[nuint_categ_col] == -3][column]]
    var_data = data_df_per_slc[column]
    draw_data_mc_stacked_hist(var_mc_bnb_cosmic, var_data_offbeam, intime_gate_scale, mc_pot_scale, total_pot, is_logx, is_logy, x_title, y_title, x_min, x_max, n_bins, out_name, True, var_data)

def abs_comp_total_pe_two_mc_stack(
    df_mc, df_data_bnb_light, df_data_offbeam_light,
    col_mc, col_data, title_x, x_min, x_max, nbins, outname,
    title_y = "", is_logx = False, is_logy = False, label_top = "",
    mc_scale = 1.533, intime_scale = 1.
):
    mc_var = df_mc[col_mc]
    data_bnb_light_var = df_data_bnb_light[col_data]
    data_offbeam_light_var = df_data_offbeam_light[col_data]

    # (kept for reference; override via intime_scale argument)
    data_offbeam_light_scale = 0.103

    # Binning
    bins = (np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
            if is_logx else np.linspace(x_min, x_max, nbins + 1))
    bin_centers = (np.sqrt(bins[:-1] * bins[1:])
                   if is_logx else 0.5 * (bins[:-1] + bins[1:]))
    bin_widths = np.diff(bins)

    fig, ax = plt.subplots(figsize=(8, 5))

    # --- Data histogram (BNB light) ---
    ax.hist(
        data_bnb_light_var, bins=bins,
        histtype="step", color="black", linewidth=2,
        label="BNB + light data"
    )

    # --- Components: compute binned counts ---
    mc_hist, _ = np.histogram(mc_var, bins=bins)
    offbeam_hist, _ = np.histogram(data_offbeam_light_var, bins=bins)

    # Apply scales
    mc_hist = mc_hist * mc_scale
    offbeam_hist = offbeam_hist * intime_scale

    # --- Stack components as bars (to show contributions) ---
    # Bottoms for stacking
    bottom0 = np.zeros_like(mc_hist, dtype=float)
    h1 = mc_hist
    h3 = offbeam_hist

    # Use bars so stack works in both linear and log-x; they also respect log-y.
    # (We avoid specifying colors explicitly so you can theme globally if you like.)
    ax.bar(bins[:-1], h1, width=bin_widths, align="edge",
           alpha=0.45, edgecolor="none", label="MC (BNB+cosmic)")
    ax.bar(bins[:-1], h3, width=bin_widths, align="edge",
           bottom=h1, alpha=0.45, edgecolor="none", label="Off-beam light")

    # --- Total prediction overlay (dashed step) ---
    pred_hist = h1 + h3
    ax.step(bin_centers, pred_hist, where="mid", linewidth=2, linestyle="--",
            label="Total prediction", color='red')

    # Scales, labels, cosmetics
    if is_logx:
        ax.set_xscale("log")
    if is_logy:
        ax.set_yscale("log")

    ax.set_xlabel(title_x)
    ax.set_ylabel(title_y if title_y else "Events")
    ax.set_xlim(x_min, x_max)

    # Legend: put data first, then components, then total
    # (Matplotlib collects in order added; this already matches that.)
    ax.legend(frameon=False)

    if label_top:
        ax.text(1.0, 1.02, label_top, transform=ax.transAxes,
                fontsize=14, fontweight='bold', ha='right')

    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.tight_layout()
    plt.show()

def draw_a_distribution(df, col, title_x, x_min, x_max, nbins, outname, title_y = "", is_logx = False, is_logy = False, label_top = ""):
    var = df[col]
    bins = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1) if is_logx else np.linspace(x_min, x_max, nbins + 1)
    bin_centers = np.sqrt(bins[:-1] * bins[1:]) if is_logx else 0.5 * (bins[:-1] + bins[1:])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(var, bins, weights=[np.ones_like(data) * 1. for data in var], histtype="step", label=["all"])
    if is_logy:
        ax.yscale('log')
    ax.set_xlabel(title_x)
    ax.set_ylabel(title_y)
    ax.legend()
    ax.text(1.0, 1.02, label_top, transform=ax.transAxes, fontsize=14, fontweight='bold', ha='right') 
    fig.savefig(outname + ".pdf", format='pdf', bbox_inches='tight')
    fig.savefig(outname + ".png", format='png', bbox_inches='tight')
    plt.show()

