import pandas as pd
import os
from pathlib import Path
import pickle
from datetime import datetime, timedelta
import xarray as xr
import torch
import numpy as np
from einops import rearrange
from aurora.batch import Batch, Metadata
from aurora.model.aurora import Aurora, AuroraSmall

def get_position(lat,lon):
    down = lat
    up = lat+0.25
    left = lon
    right = lon+0.25
    print(lat)
    print(lon)

    # change to pixel
    v=[[int((40-up)//0.25),    int((left-100)//0.25)],
       [int((40-up)//0.25),    int((right-100)//0.25)],
       [int((40-down)//0.25),  int((left-100)//0.25)],
       [int((40-down)//0.25),  int((right-100)//0.25)]]

    # change to patch
    e=[]
    for idx, (vi, ei) in enumerate(zip(v, [((40-up)//1, (left-100)//1),
                                                   ((40-up)//1, (right-100)//1),
                                                   ((40-down)//1, (left-100)//1),
                                                   ((40-down)//1, (right-100)//1)])):
        if vi[0] < 0 or vi[0] >= 180 or vi[1] < 0 or vi[1] >= 180:
            e.append(-1)
        else:
            e.append(int(ei[0]*45 + ei[1]))

    return v, e

if __name__ == "__main__":
    i = 100
    while i <= 145:
        ret = get_position(5, i)
        print(ret)
        i += 0.25