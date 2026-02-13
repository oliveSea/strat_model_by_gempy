""" 
(c) 2025 by Filippe Ferreira, licensed under CC-BY 4.0
This script prepares the data for geological modeling with GEmpy. It includes the following steps:

1) Download data 
    Drill cores: https://www.lfu.bayern.de/gdi/dls/daten/bohrungen/bohrungen_epsg25832_shp.zip  save in data\geo\bohrungen_epsg25832_shp
    Surface geology: https://www.lfu.bayern.de/gdi/dls/daten/dgk25/dgk25_epsg25832_shp.zip      save in data\geo\dgk25_epsg25832_shp
    DEM-Germany (30m): https://www.opendem.info/download_srtm.html or https://search.earthdata.nasa.gov/search/granules (needs login)
    DEM Bayern 
        1m: https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=dgm1 or
        5m: https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=dgm5
2) Convert data to required format
    Drill cores:
        - Drill core data: bohrungen_stammdaten.csv
        - Extract coordinates from shp and merge with drill core data
        - Layer data: bohrungen_schichten.csv (Formations and Upper and lower depth of each layer)
    Export as single csv containing:
        - ID(Drill core OBJEKTID), X(Easting), Y(Northing), Z(Layer bottom depth in m above sea level), Formation(Layer key)
"""
import multiprocessing
import os
from numpy import random,floor,ceil, stack
import requests
import zipfile
from osgeo import gdal, ogr, osr
import pandas as pd
import json
import sqlite3
from matplotlib import pyplot as plt

# PARAMETERS
# Pathes
model_name =           "gempy_model_test"                                           # Model name
model_out_folder =      os.path.join("out", model_name)                             # Output folder
model_dc_sp_path =      os.path.join(model_out_folder, "model_surface_points.csv")  # Drill core surface points
model_dc_ori_path =     os.path.join(model_out_folder, "model_orientations.csv")    # Drill core orientations
dc_tbl_path =           r"data\geo\bohrungen_epsg25832_shp\bohrungen_stammdaten.csv"
dc_shp_path =           r"data\geo\bohrungen_epsg25832_shp\bohrungen.shp"
dc_layer_tbl_path =     r"data\geo\bohrungen_epsg25832_shp\bohrungen_schichten.csv"
# geo_color_dict =        r"data\geo\geo_color_dict.json"
geo_shp_path =          r"data\geo\dgk25_epsg25832_shp\dGK25\dGK25\Vektordaten\GeolEinheit.shp"
# geo_stylx_path =        r"data\geo\dgk25_epsg25832_shp\dGK25\dGK25\Visualisierung\LfU-GK25.stylx"
topo_de_path =          r"data\topo\srtm_germany_dtm.tif"
topo_dgm_folder =       os.path.join(r"data\topo", "dgm")   # Folder where topographic data will be saved
topo_de_crop_path =     os.path.join(model_out_folder, "model_topograpy.tif")
topo_xyz_path =         os.path.join(model_out_folder, "model_topograpy.xyz")
dc_min_depth =          50 # in m, drill cores with max depth smaller than this (e.g. shallow drill cores) will be ignored
model_bbox =            [552500, 5532000, 556200, 5535600] # minx, miny, maxx, maxy in model srs (here in m)
model_srs =             "EPSG:25832" # Default coordinate system: Should be in meters and be valid over the whole bbox
model_max_depth =       250 # Max depth of layers to consider, in m
formation_ignore_list = [
    "Grenzgelbkalkstein",
    "Hangschutt, pleistozän bis holozän",
    "Holozän-Ablagerung",
    "Lößlehm, sandig, pleistozän",
    "Pleistozän-Ablagerung",
    "Quartär-Ablagerung",
    "Solling-Formation und Felssandstein"
] 
formation_simplify_dict = {
    "Grenzquarzit (Oberer Buntsandstein) und Oberer Buntsandstein 2":"Buntsandstein",
    "Untere Röttonsteine":"Buntsandstein",
    "Rötquarzit":"Buntsandstein",
    "Obere Röttonsteine":"Buntsandstein",
    "Oberer Buntsandstein (Röt-Formation)":"Buntsandstein",
    "Oberer Buntsandstein 4":"Buntsandstein",
    "Untere Röttonsteine bis Obere Röttonsteine":"Buntsandstein",
    "Unterer Muschelkalk 1":"Unterer Muschelkalk",
    "Unterer Muschelkalk 1 bis Unterer Muschelkalk 2":"Unterer Muschelkalk",
    "Unterer Muschelkalk 2":"Unterer Muschelkalk",
    "Unterer Muschelkalk 2 bis Unterer Muschelkalk 3":"Unterer Muschelkalk",
    "Unterer Muschelkalk 3":"Unterer Muschelkalk",
}

#List of formations(stratigraphical units) to ignore
# Reference image
# osm_def_path =        r"data\img\frmt_wms_openstreetmap_tms.xml" #Open street map definition file (XYZ tiles)
dgk25_def_path =        r"data\img\dgk25_lfu.xml" #Bayern geological map map definition file (WMS)
ref_out_img =           os.path.join(model_out_folder, "bg.tif")
osm_sr =                "EPSG:3857" # OpenStreetMap SRS
open_geodata_url_dict = {
    "laz":r"https://geodaten.bayern.de/odd_data/laser/{x_y}.laz",
    "dgm1":r"https://download{w}.bayernwolke.de/a/dgm/dgm1/{x_y}.tif",
    "dgm5":r"https://download{w}.bayernwolke.de/a/dgm/dgm5xyz/{x_y}.zip", #already as xyz (x_y.txt inside zip)
    "dop40":r"https://download{w}.bayernwolke.de/a/dop40/data/{x_y}.tif",
    "n_workers":4
}
# GDAL
# Enable GDAL/OGR exceptions
gdal.UseExceptions()


# FUNCTIONS
def cmyk2rgb(cmyk):
    """Converts CMYKa to RGBA
    """
    c, m, y, k, a = [v/100 for v in cmyk]
    r = int(255 * (1 - c) * (1 - k))
    g = int(255 * (1 - m) * (1 - k))
    b = int(255 * (1 - y) * (1 - k))
    a = int(100 * a)
    return (r, g, b, a)

def get_fill_color_from_content(x):
    """Extracts fill color from CIM JSON
    ### Args:
        x: CIM JSON string (pandas row)
    """
    default_color = [0,0,0,0]# RGBA (Transparent)

    # json output: '{"type":"CIMPolygonSymbol","symbolLayers":[{"type":"CIMCharacterMarker","enable":true,"anchorPointUnits":"Relative","dominantSizeAxis3D":"Y","size":45,"billboardMode3D":"FaceNearPlane","markerPlacement":{"type":"CIMMarkerPlacementInsidePolygon","gridType":"Fixed","randomness":100,"seed":5316,"stepX":25.664062999999999,"stepY":25.664062999999999,"clipping":"ClipAtBoundary"},"characterIndex":177,"fontFamilyName":"LfUFontsGK25","fontStyleName":"Regular","fontType":"Unspecified","scaleX":1,"symbol":{"type":"CIMPolygonSymbol","symbolLayers":[{"type":"CIMSolidFill","enable":true,"color":{"type":"CIMCMYKColor","values":[40,60,80,0,100]}}]},"scaleSymbolsProportionally":true,"respectFrame":true},{"type":"CIMSolidFill","enable":true,"colorLocked":true,"color":{"type":"CIMCMYKColor","values":[0,0,15,0,100]}}]}\x00'
    #get color
    json_str = json.loads(x.rsplit("\x00")[0])
    if "symbol" in json_str["symbolLayers"][0].keys():
        color = json_str["symbolLayers"][0]["symbol"]["symbolLayers"][0]["color"]
        if "CMYK" in color["type"]:
            color_rgba = cmyk2rgb(color["values"])
        else:    
            color_rgba = color["values"]
    else:
        color_rgba = default_color
    return color_rgba

def stylx2dict(stylx_path,out_dict_path):
    """Reads stylx file and returns a dict with layer {ID:COLOR}
        !Only fill color!: ignore symbols, strokes,etc.
        Write output to out_dict_path
        ### Args:
            - stylx_path [str]: path to stylx file
            - out_dict_path [str]: path to output dict
    """
    if os.path.exists(out_dict_path):
        with open(out_dict_path, "r") as f:
            return json.load(f)
    conn =  sqlite3.connect(stylx_path)
    c = conn.cursor()
    c.execute("SELECT name FROM sqlite_master WHERE type='table';")
    #Tables: [('ITEMS',), ('CLASSES',), ('meta',), ('BINARY_CLASSES',), ('BINARIES',), ('STYLE_ITEM_BINARY_REFERENCES',)]
    print(c.fetchall())
    c.execute("SELECT KEY,CATEGORY,CONTENT FROM ITEMS WHERE CLASS=5")# FROM CLASSES")
    # CLASS=3 point data, 4: line, 5=polygon #here only 5 is needed #SELECT * FROM CLASSES for full list)
    # ITEMS fields: ID,CLASS,CATEGORY,NAME,TAGS,CONTENT,KEY
        # KEY:layer ID
        # CATEGORY: Age(System)
        # CONTENT: JSON symbol data
    rows = c.fetchall()
    conn.close()
    df = pd.DataFrame(rows, columns=["KEY","SYSTEM","COLOR"])
    #read as json
    df["COLOR"] = df["COLOR"].apply(lambda x: get_fill_color_from_content(x))
    df = df.set_index("KEY")
    color_dict = df.to_dict(orient="index")
    with open(out_dict_path, "w") as f:
        json.dump(color_dict, f)
    return color_dict

def load_dc_data(dc_tbl_path, dc_shp_path, dc_layer_tbl_path, dc_min_depth, model_bbox, model_max_depth, formation_ignore_list, out_dc_sp_path):
    """Loads drill cores and layer data into GEmpy format:
        X,Y,Z,formation
        where X=Easting, Y=Northing, Z=Depth of base, formation=layer Key
    ### Args:
        - dc_tbl_path [str]: path to drill core table
        - dc_shp_path [str]: path to drill core shapefile
        - dc_layer_tbl_path [str]: path to drill core layer table
        - dc_min_depth [float]: minimum depth of drill cores to be included
        - model_bbox [list]: bounding box of the model [minx, miny, maxx, maxy]
        - model_max_depth [float]: maximum depth of the model
        - formation_ignore_list [list]: list of formations to ignore
        - out_dc_sp_path [str]: path to output drill core data (csv file)
    """
    if os.path.exists(out_dc_sp_path):
        print(f"File {out_dc_sp_path} already exists. Skipping...")

        # Get stratigraphic data
        dc_tbl = pd.read_csv(model_dc_sp_path, sep=',')
        return dc_tbl
    #load drill core shapefile data
    #get objektid,x,y from shp
    dc_ds = ogr.Open(dc_shp_path)
    dc_lyr = dc_ds.GetLayer()
    # Shapefile fields: ['ObjektID', 'Bilder', 'Endteufe', 'Bohrjahr', 'Bohrverf', 'Schichten', 'DatenGW', 'DatenAB', 'AnalyseGW', 'Bohrgut']
    # Set spatial filter (only drill cores within model bbox)
    dc_lyr.SetSpatialFilterRect(*model_bbox)
    #Set attribute filter: Only drill cores with max depth > dc_min_depth
    dc_lyr.SetAttributeFilter(f"Endteufe > {dc_min_depth}")
    # get geometry
    dc_records=[(f.GetField("ObjektID"), f.GetGeometryRef().GetX(), f.GetGeometryRef().GetY()) for f in dc_lyr]
    dc_shp_tbl = pd.DataFrame.from_records(dc_records,
        columns=["ObjektID", "X", "Y"],
    )
    #load drill core table data 
    # Columns: 'ObjektID', 'Gemeinde', 'TK_Nr', 'TK_Name', 'Ansatzhoeh', 'Endteufe', 'Bohrjahr', 'Bohrverf']
    dc_tbl = pd.read_csv(dc_tbl_path, sep=",")
    #remove unused columns
    dc_tbl.drop(columns=['Gemeinde', 'TK_Nr', 'TK_Name', 'Endteufe', 'Bohrjahr', 'Bohrverf'], inplace=True)
    #merge with shp data
    dc_tbl = dc_shp_tbl.merge(dc_tbl, on="ObjektID", how="left")
    print(f"Loaded {len(dc_tbl)} drill cores")
    
    #load layer data
    # Columns: "ObjektID","Obergrenz","Untergrenz","PetBez","DIN","Farbe","Zustand","Feuchte","Strati","QS","Bearbdatum"
    dc_layer_tbl = pd.read_csv(dc_layer_tbl_path, sep=",")
    # merge layer data only for previously filtered drill cores  (left join on dc_tbl)
    dc_tbl = dc_tbl.merge(dc_layer_tbl, on="ObjektID", how="left")
    #remove drill cores with its upper limit depth < model_max_depth
    dc_tbl = dc_tbl[dc_tbl["Obergrenz"].str.replace(",",".").astype(float)<model_max_depth]
    #TODO: Set Untergrenz>max_depth to max_depth?
    #Drop rows with missing data
    dc_tbl.dropna(subset=["Ansatzhoeh","Obergrenz","Untergrenz","Strati"], inplace=True)
    #Calculate Z as drill core altitude(Ansatzhoeh) - lower limit of drill core m above sea level
    dc_tbl["Z"] = dc_tbl["Ansatzhoeh"].str.replace(",",".").astype(float) - dc_tbl["Untergrenz"].str.replace(",",".").astype(float)
    #remove unused columns
    dc_tbl.drop(columns=["Ansatzhoeh","Obergrenz","Untergrenz","PetBez","DIN","Farbe","Zustand","Feuchte","QS","Bearbdatum"], inplace=True)
    dc_tbl.rename(columns={"Strati":"formation"}, inplace=True) #Could also use "PetBez" or "DIN" for formation
    
    # Simplify layers
    # Remove unwanted formations
    if len(formation_ignore_list)>0:
        dc_tbl = dc_tbl[~dc_tbl["formation"].isin(formation_ignore_list)]
    # Rename
    dc_tbl["formation"] = dc_tbl["formation"].apply(lambda x: formation_simplify_dict[x] if x in formation_simplify_dict.keys() else x)
    # Sort by objektid, then depth
    dc_tbl = dc_tbl.sort_values(by=["ObjektID","Z"], ascending=[True, True]).reset_index(drop=True)
    # If consecutive layers with same ObjektID and formation, keep only the deepest (last) of the consecutive rows
    dc_tbl = dc_tbl.groupby(["ObjektID"]).apply(lambda x: x.loc[x["formation"].shift(-1) != x["formation"]],include_groups=False).reset_index(drop=True)

    # Save to output csv file
    dc_tbl[["X","Y","Z","formation"]].to_csv(out_dc_sp_path, index=False)
    print(f"Loaded {len(dc_tbl)} layers with {len(dc_tbl['formation'].unique())} unique formations")
    
    return dc_tbl[["X","Y","Z","formation"]]


def transform_coord(x, y, srs_in_code, srs_out_code):
    """Transforms coordinates from srs_in to srs_out
    ### Args:
        - x,y: coordinates
        - srs_in_code: input srs code e.g. "EPSG:25832"
        - srs_out_code: output srs code
    """
    if srs_in_code == srs_out_code:
        return x, y
    srs_in = osr.SpatialReference()
    srs_in.ImportFromEPSG(int(srs_in_code.split(":")[-1]))
    srs_out = osr.SpatialReference()
    srs_out.ImportFromEPSG(int(srs_out_code.split(":")[-1]))
    ct = osr.CoordinateTransformation(srs_in, srs_out)
    # !! if default output of SRS is in lat,long (e.g.EPSG:4326), transform will return y,x!!
    return list(ct.TransformPoint(x, y)[:2])


def crop_raster(in_raster_ds, bbox, out_raster_path, **translate_opts):
    """Creates a background image from OpenStreetMap at the bounding box
    ### Args:
        - in_raster_ds [gdal.Dataset]: input raster dataset
        - bbox [list]: bounding box [minx, miny, maxx, maxy]
        - out_raster_path [str]: path to output raster file
        - translate_opts [dict]: gdal.Translate options
    """
    if os.path.exists(out_raster_path):
        print(f"crop_raster: Image {out_raster_path} already exists. Skipping... ")
        return
    if not os.path.exists(os.path.dirname(out_raster_path)):
        os.makedirs(os.path.dirname(out_raster_path))
    
    # Make translate options
    default_translate_ops = {
        "format": "GTiff",
        "projWin": [
            bbox[0],#ulx
            bbox[3],#uly
            bbox[2],#lrx
            bbox[1],#lry
        ],
        "projWinSRS": model_srs,
        # "xRes":int(max(bbox[2]-bbox[0], bbox[3]-bbox[1])/1000), # resolution(pixel size) in meters
        # "yRes":int(max(bbox[2]-bbox[0], bbox[3]-bbox[1])/1000),
        "resampleAlg": "lanczos", # resampling algorithm: nearest|bilinear|cubic|cubicspline|lanczos|average|rms|mode
        "width": 1000,    #width in pixels
        # "height": 1000, #height in pixels (if not set, will be calculated from width and aspect ratio - !recommended!)   
        # "outputBounds":[bbox[0],bbox[3],bbox[2],bbox[1]],#ulx,uly,lrx,lry
        # "outputSRS":model_srs, #output SRS !!Wont reproject: use warp for reprojection!!
    }
    for k,v in default_translate_ops.items():
        if k not in translate_opts.keys():
            translate_opts[k] = v
    #Translate
    trans_opts = gdal.TranslateOptions(**translate_opts)
    gdal.Translate(out_raster_path, in_raster_ds, options=trans_opts)
    
    print(f"Image saved to {out_raster_path}")

def raster2xyz(in_raster_ds, out_xyz_path, **warp_opts):
    """ Convert single band raster to xyz csv file (X,Y,Z)
    ### Args:
        - in_raster_ds [gdal.Dataset]: input raster dataset
        - out_xyz_path [str]: path to output xyz file
        - warp_opts [dict]: gdal.Warp options
    """
    if os.path.exists(out_xyz_path):
        print(f"crop_raster: File {out_xyz_path} already exists. Skipping... ")
        return
    if not os.path.exists(os.path.dirname(out_xyz_path)):
        os.makedirs(os.path.dirname(out_xyz_path))
    default_warp_ops = {
        "format": "XYZ",
    }
    for k,v in default_warp_ops.items():
        if k not in warp_opts.keys():
            warp_opts[k] = v
    #Warp to temp XYZ file
    w_opts = gdal.WarpOptions(**warp_opts)
    gdal.Warp(out_xyz_path, in_raster_ds, options=w_opts)
     
    print(f"XYZ file saved to {out_xyz_path}")

def download_od(service_name, x_y, out_folder_path):
    """ Download open geodata from url and, if necessary, unzip it to out_folder_path
        multiprocessing 5 files downloading at the same time
    Args:
        service_url (str): url of the service to download the data from
        x_y (tuple): tuple containing the x and y coordinates of the tile to download (coordinates(x,y) or tile coordinates (x and y/1000), UTM32N, m)
        out_folder_path (str): path to the folder where the data will be saved
    """
    x,y = [float(val) for val in x_y]
    if x>1E4 and y>1E5:         
        # locate x y tile  origin from UTM coordinates
        x = floor(x/1000)
        y = floor(y/1000)
    if service_name== "dop40":
        x = 32000+x     # starts with 32 (identifies UTM32)
    # Download the file
    data_url = open_geodata_url_dict[service_name].replace("{x_y}",f"{int(x)}_{int(y)}").replace("{w}",f"{random.randint(1,open_geodata_url_dict["n_workers"])}")
    print(data_url)
    out_base_name = os.path.basename(data_url)
    out_dir_path = os.path.join(out_folder_path,service_name)
    out_file_path = os.path.join(out_dir_path,out_base_name)
    # out_ext = os.path.splitext(out_file_path)[-1]                              
    if os.path.exists(out_file_path):
        print(f"\n{out_file_path} already exists. Skipping...")
        return out_file_path
    
    # Create the output folder if it doesn't exist
    if not os.path.exists(out_dir_path):
        os.makedirs(out_dir_path)
    r = requests.get(data_url, stream=True)
    if r.status_code == 200:
        with open(out_file_path, 'wb') as fd:
            for chunk in r.iter_content(chunk_size=128):
                fd.write(chunk)
        # Unzip the file if necessary
        if out_file_path.endswith(('.zip','.laz')):
            with zipfile.ZipFile(out_file_path, 'r') as zip_ref:
                zip_ref.extractall(out_folder_path)
            # Delete the zip file
            os.remove(out_file_path)
        print(f"\ndownloaded {out_file_path}")
    else:
        print(f"\nerror downloading {out_file_path}. Skipping...")   
    
    return out_file_path

def download_od_multi(service_name, bbox, out_folder_path):
    """ Download multiple data within a bbox from open geodata service using multiprocessing
        maximum concurrent downloads = 5
    Args:
        service_name (str): name of the service to download the data from
        bbox (list): list of coordinates of the bounding box (xmin,ymin,xmax,ymax)
        out_folder_path (str): path to the folder where the data will be saved
    """
    max_concurrent_downloads = 4
    # Create a list of x,y coordinates to download
    x_coords = list(range(int(bbox[0]//1000),int(bbox[2]//1000) + 1))
    y_coords = list(range(int(bbox[1]//1000),int(bbox[3]//1000) + 1))
    xy_coords = [(x, y) for x in x_coords for y in y_coords]
    
    # Download the data using multiprocessing
    pool = multiprocessing.Pool(processes=max_concurrent_downloads)
    res = []
    for xy in xy_coords:
        res+= [pool.apply_async(download_od, args=(service_name, xy, out_folder_path))]
    pool.close()
    pool.join()
    return [r.get() for r in res]

def plot_drill_cores(img_ds,dc_df):
    """"PLot drill cores on top of reference img
    """
    if isinstance(img_ds,str):
        img_ds =  gdal.Open(img_ds)
    cols = img_ds.RasterXSize
    rows = img_ds.RasterYSize        
    n_bands = img_ds.RasterCount
    img_arr = stack([img_ds.GetRasterBand(ii+1).ReadAsArray() for ii in range(n_bands) if ii<=3],axis=-1) #RGB(A) bands
    min_x,px_w,_,max_y,_,px_h = img_ds.GetGeoTransform() 
    img_plot_extent = (min_x,min_x+px_w*cols,max_y-rows*(-1*px_h), max_y) # left, right, bottom, top)
    fig, ax = plt.subplots()
    im = ax.imshow(img_arr, aspect = "equal", extent=img_plot_extent)
    ax.scatter(dc_df["X"],dc_df["Y"])
    plt.show()
    print("")
    img_ds = None


"""
TASKS:
    - Select bounding box in UTM coordinates #TODO: use matplotlib (mpltoolkit basemap) to interactivelz select bbox? For now, use pre-defined bbox
    - Get layer colors from stylx file. if not found, use random colors #TODO: Colors are based on shortname but stratigraphy is given in shortname
    - Load drill cores main table and stata data as dfs. #TODO: Add color to layer data (Only short name available in stylx and only long name in shp)
    - Crop background image and DEM data to bounding box
    - TODO: 
"""
if __name__ == "__main__":
    # bbox_osm = (
    #     transform_coord(model_bbox[0], model_bbox[1], model_srs, osm_sr)
    #     + transform_coord(model_bbox[2], model_bbox[3], model_srs, osm_sr)
    # )  
    # color_dict = stylx2dict(geo_stylx_path)
    # Load drill core data
    dc_df = load_dc_data(dc_tbl_path, dc_shp_path, dc_layer_tbl_path, dc_min_depth, model_bbox, model_max_depth, formation_ignore_list, model_dc_sp_path)
    
    #Create background image 
    # from OpenStreetMap
    # texture_ds = gdal.Open(osm_def_path)
    # or from geological map
    texture_ds = gdal.Open(dgk25_def_path)
    # Crop it to bbox
    crop_raster(texture_ds, model_bbox, ref_out_img)
    #Plot it
    plot_drill_cores(ref_out_img, dc_df)
    texture_ds = None

    
    # Make DEM mosaic (virtual raster)
    dem_path_list = download_od_multi("dgm1", model_bbox, topo_dgm_folder)
    # raster_files = [f for f in os.listdir(topo_dgm_folder) if f.endswith(".tif")]   
    dem_vrt_path = os.path.join(topo_dgm_folder, "mosaic.vrt")
    dem_ds = gdal.BuildVRT(dem_vrt_path, dem_path_list)
    # Crop DEM to model bbox
    crop_raster(dem_ds, model_bbox, topo_de_crop_path,
                xRes=0,yRes=0)
    dem_ds = None
    # Convert DEM to xyz
    dem_crop_ds = gdal.Open(topo_de_crop_path)
    raster2xyz(dem_crop_ds, topo_xyz_path, dstSRS= model_srs)
    dem_crop_ds = None

    # Make dummy orientations file
    # get first row for unique formations, set azimuth, dip to 0 polarity=1
    dummy_ori_df = dc_df.groupby("formation").first().reset_index()
    dummy_ori_df["azimuth"] = 90
    dummy_ori_df["dip"] = 0
    dummy_ori_df["polarity"] = 1
    dummy_ori_df[["X","Y","Z","azimuth","dip","polarity","formation"]].to_csv(model_dc_ori_path, index=False)
