// WBPP injection point for DWT-Drizzle.
//
// Select this file as Pipeline builder in WBPP:
//   Pipeline > Pipeline scripting > Pipeline builder
//
// The standard WBPP light pipeline is assembled and the DWT operation is
// queued before standard integration. Update preparation and installation run
// once inside the DWT operation, after all component scripts have been loaded.

let dwtBuilderDirectory = File.extractDrive( engine.pipelineBuilderScriptFile )
   + File.extractDirectory( engine.pipelineBuilderScriptFile );
engine.pipelineManager.buildPipelineForLight();

let dwtOperationIndex = findDwtInsertionIndex();
let dwtRunConfig;
let dwtOperationBlock = new BPPOperationBlock( "DWT-Drizzle (Rust)", undefined, true );
let dwtSpace = {
   label: dwtOperationBlock.name,
   size: estimateDwtDiskSpace( readDwtConfiguration( engine, false, false ) )
};
dwtOperationBlock.spaceRequired = () => dwtSpace.size;
if ( engine.WS )
   engine.WS.dwtDrizzle = dwtSpace;
dwtOperationBlock.envForScript = function()
{
   return { name: this.name, status: this.status };
};
dwtOperationBlock._run = function( env, requestInterruption )
{
   console.noteln( "* DWT-Drizzle Pipeline builder: <raw>" + engine.pipelineBuilderScriptFile + "</raw>" );
   console.flush();
   let dwtDirectory = engine.outputDirectory + "/DWT";
   let cfg = dwtRunConfig || readDwtConfiguration( engine, false );
   let excludedFrames = new Set( cfg.excludeFrames.map( dwtPathKey ) );
   recoverDwtStagedProducts( engine.outputDirectory + "/master" );
   if ( cfg.autoUpdate )
      runDwtUpdatePhase( env, "Prepare" );

   let groups = dwtLightGroups();
   let completed = 0;
   let autocropProducts = [];
   for ( let g = 0; g < groups.length; ++g )
   {
      if ( dwtInterruptionRequested() )
         return OperationBlockStatus.CANCELED;
      let group = groups[ g ];
      if ( group.fastIntegrationData && group.fastIntegrationData.enabled )
      {
         console.warningln( "** Warning: DWT-Drizzle skips FAST Integration group " + group.folderName( false ) + "." );
         continue;
      }
      let activeFrames = group.activeFrames().filter( function( frame )
      {
         let source = dwtSourceForFrame( frame );
         if ( source == undefined )
            return false;
         let input = frame.fileItem.filePath;
         if ( dwtFrameIsExcluded( frame, source, excludedFrames ) )
         {
            console.noteln( "* DWT-Drizzle excluded frame: " + input );
            return false;
         }
         return true;
      } );
      if ( activeFrames.length == 0 )
         continue;
      if ( group.isCFA && group.associatedRGBchannel == undefined )
      {
         console.warningln( "** Warning: DWT-Drizzle skips undebayered CFA group " + group.folderName( false ) + "." );
         continue;
      }
      if ( cfg.frameLimit > 0 && activeFrames.length > cfg.frameLimit )
      {
         console.noteln( "* DWT-Drizzle frame limit: using the first " + cfg.frameLimit + " of " + activeFrames.length + " active frames" );
         activeFrames = activeFrames.slice( 0, cfg.frameLimit );
      }
      let firstSource = dwtSourceForFrame( activeFrames[ 0 ] );
      let firstWindow = ImageWindow.open( firstSource )[ 0 ];
      if ( firstWindow == null || firstWindow.isNull )
      {
         console.warningln( "** Warning: cannot open calibrated frame: " + firstSource );
         continue;
      }
      let width = firstWindow.mainView.image.width;
      let height = firstWindow.mainView.image.height;
      firstWindow.forceClose();
      let groupName = sanitizeDwtName( group.folderName( false ) );
      dwtOperationBlock.groupDescription = groupName + " | Exporting calibrated frames";
      console.noteln( "* DWT-Drizzle exporting " + activeFrames.length + " calibrated frames for " + groupName );
      console.flush();
      let groupHash = new CryptographicHash( CryptographicHash.SHA256 );
      let groupSuffix = String( groupHash.hash( group.id ).toHex() ).slice( 0, 12 );
      let groupDirectory = dwtDirectory + "/runs/" + groupName + "~" + groupSuffix;
      ensureDwtDirectory( groupDirectory );
      cleanupDwtRasterFiles( groupDirectory );
      let prepareRequest = makeDwtRequest( engine, groupDirectory, width, height, cfg );
      try
      {
         for ( let f = 0; f < activeFrames.length; ++f )
         {
            dwtOperationBlock.groupDescription = groupName + " | Exporting calibrated frame "
               + ( f + 1 ) + "/" + activeFrames.length;
            if ( dwtInterruptionRequested() )
               return OperationBlockStatus.CANCELED;
            let frame = activeFrames[ f ];
            let source = dwtSourceForFrame( frame );
            let stem = sanitizeDwtName( File.extractName( source ) );
            let rasterFile = groupDirectory + "/" + f + "-" + stem + ".f32le";
            if ( !writeCalibratedFloat32( source, rasterFile, width, height ) )
            {
               console.warningln( "** Warning: cannot export frame as a matching single-channel raster: " + source );
               continue;
            }
            let descriptor = frame.descriptor || {};
            let processed = frame.fileItem.processed[ frame.associatedID ] || {};
            let solver = frame.fileItem.solverParams || {};
            let timestamp = solver.timestamp || solver.observationTimestamp;
            let xdrz = cfg.useXdrzSeeds && frame.drizzleFile ? frame.drizzleFile : null;
            prepareRequest.frames.push( {
               enabled: true,
               source: source,
               registered: processed[ BPP.FrameProcessingStep.REGISTRATION ] || null,
               xdrz: xdrz,
               has_xdrz: xdrz != null,
               fwhm: isFinite( descriptor.FWHM ) ? descriptor.FWHM : null,
               noise: isFinite( descriptor.noise ) ? descriptor.noise : null,
               signal: isFinite( descriptor.PSFSignalWeight ) ? descriptor.PSFSignalWeight : null,
               exposure: isFinite( frame.exposureTime ) ? frame.exposureTime : null,
               observation_timestamp_ms: Number.isSafeInteger( timestamp ) && timestamp > 0 ? timestamp : null,
               raster: rasterFile,
               background: isFinite( descriptor.median ) ? descriptor.median : null
            } );
         }
         if ( dwtInterruptionRequested() )
            return OperationBlockStatus.CANCELED;
         let requestFile = groupDirectory + "/wbpp-request.json";
         File.writeTextFile( requestFile, JSON.stringify( prepareRequest, null, 2 ) );
         cfg.requestFile = requestFile;
         if ( prepareRequest.frames.length == 0 )
         {
            console.warningln( "** Warning: no calibrated frames were exported for DWT-Drizzle group " + groupName + "." );
            continue;
         }
         let groupResult = executeDwtGroup(
            env, requestInterruption, cfg, requestFile, groupDirectory, groupName, groupSuffix, group );
         let groupStatus = groupResult != null && typeof groupResult.status != "undefined"
            ? groupResult.status
            : groupResult;
         if ( groupResult == null || groupStatus == OperationBlockStatus.FAILED )
            this.statusMessage = "DWT-Drizzle failed for " + groupName;
         if ( groupStatus != OperationBlockStatus.DONE )
            return typeof groupStatus == "number" ? groupStatus : OperationBlockStatus.FAILED;
         completed++;
         if ( groupResult != null && groupResult.autocropProduct != null )
            autocropProducts.push( groupResult.autocropProduct );
      }
      finally
      {
         cleanupDwtRasterFiles( groupDirectory );
      }
   }

   if ( completed == 0 )
   {
      console.warningln( "** Warning: no DWT-Drizzle light groups were processed." );
      env.params.processLogger.addWarning( "No DWT-Drizzle light groups were processed." );
      this.hasWarnings = true;
   }
   let autocropStatus = saveDwtAutocropProducts( env, requestInterruption, autocropProducts );
   if ( autocropStatus != OperationBlockStatus.DONE )
   {
      this.statusMessage = autocropStatus == OperationBlockStatus.CANCELED
         ? "DWT-Drizzle autocrop canceled"
         : "DWT-Drizzle autocrop failed";
      return autocropStatus;
   }
   if ( cfg.autoUpdate )
      runDwtUpdatePhase( env, "Apply" );
   this.statusMessage = completed + " light group(s) integrated";
   console.noteln( "* DWT-Drizzle handoff complete: " + completed + " group(s)." );
   console.flush();
   return OperationBlockStatus.DONE;
};
engine.operationQueue.operations.splice( dwtOperationIndex, 0, {
   operation: dwtOperationBlock,
   params: {
      processLogger: engine.processLogger
   }
} );
let firstChangedIndex = dwtOperationIndex;
if ( typeof editDwtSettings == "function" && !engine.automationMode )
{
   let settingsOperation = new BPPOperationBlock( "DWT-Drizzle Settings", undefined, true );
   settingsOperation._run = function( env, requestInterruption )
   {
      try
      {
         dwtRunConfig = undefined;
         let cfg = readDwtConfiguration( engine, true );
         if ( !editDwtSettings( cfg, dwtNumericSettings(), settings => saveDwtProjectSettings( engine, settings ) ) )
         {
            this.statusMessage = "DWT-Drizzle settings canceled";
            requestInterruption();
            return OperationBlockStatus.CANCELED;
         }
         dwtRunConfig = cfg;
         dwtSpace.size = estimateDwtDiskSpace( cfg );
         this.statusMessage = "Project settings saved";
         return OperationBlockStatus.DONE;
      }
      catch ( error )
      {
         let message = error.message || String( error );
         this.statusMessage = message;
         console.criticalln( "** Error: " + message );
         env.params.processLogger.addError( message );
         requestInterruption();
         return OperationBlockStatus.FAILED;
      }
   };
   engine.operationQueue.operations.unshift( { operation: settingsOperation, params: { processLogger: engine.processLogger } } );
   firstChangedIndex = 0;
}
for ( let i = firstChangedIndex; i < engine.operationQueue.operations.length; ++i )
   engine.operationQueue.operations[ i ].operation.__index__ = i;

function dwtLightGroups()
{
   return engine.groupsManager.groupsForMode( BPP.GroupingMode.POST ).filter( function( group )
   {
      return group.isActive && group.imageType == ImageType.Light
         && group.associatedRGBchannel != BPP.AssociatedChannel.COMBINED_RGB;
   } );
}

function dwtFrameIsExcluded( frame, source, excludedFrames )
{
   return excludedFrames.has( dwtPathKey( frame.fileItem.filePath ) )
      || ( source != undefined && excludedFrames.has( dwtPathKey( source ) ) );
}

function estimateDwtDiskSpace( cfg )
{
   let scale = cfg.drizzleEnabled ? Math.fround( cfg.drizzleScale ) : 1;
   let excludedFrames = new Set( cfg.excludeFrames.map( dwtPathKey ) );
   let bytes = 0;
   for ( let group of dwtLightGroups() )
   {
      if ( ( group.fastIntegrationData && group.fastIntegrationData.enabled )
         || ( group.isCFA && group.associatedRGBchannel == undefined ) )
         continue;
      let size = group.size;
      if ( !size || !( size.width > 0 && size.height > 0 ) )
         continue;
      let frames = group.activeFrames();
      if ( excludedFrames.size > 0 )
         frames = frames.filter( frame => !dwtFrameIsExcluded( frame, dwtSourceForFrame( frame ), excludedFrames ) );
      let count = cfg.frameLimit > 0 ? Math.min( frames.length, cfg.frameLimit ) : frames.length;
      if ( count == 0 )
         continue;

      let inputBytes = size.width * size.height * 4 * count;
      // Use the nominal canvas with a one-pixel margin on each side.
      let outputPixels = Math.ceil( ( size.width + 2 ) * scale ) * Math.ceil( ( size.height + 2 ) * scale );
      // Input frames, three temporary 4-byte output rasters, the full master,
      // the autocrop master and their embedded crop mask.
      bytes += inputBytes + outputPixels * 28;
   }
   return Math.min( bytes, Number.MAX_SAFE_INTEGER );
}

function makeDwtRequest( engine, outputDirectory, width, height, config )
{
   return {
      schema: "dwt-wbpp-command/1",
      source: "PixInsight/WBPP",
      calibrated_directory: engine.outputDirectory + "/calibrated",
      registered_directory: engine.outputDirectory + "/registered",
      output_directory: outputDirectory,
      frames: [],
      raster: {
         directory: outputDirectory,
         file_extension: "f32le",
         width: width,
         height: height,
         dtype: "float32-le"
      },
      options: {
         clarity_exponent: config.clarityExponent,
         snr_exponent: config.snrExponent,
         snr_clip: config.snrClip,
         detail_snr: config.detailSnr,
         flux_power: config.fluxPower,
         sharp_weight: config.sharpWeight,
         rejection_sigma: config.rejectionSigma,
         rejection_fraction: config.rejectionFraction,
         drizzle_scale: config.drizzleEnabled ? config.drizzleScale : 1.0,
         drizzle_pixfrac: config.drizzleEnabled ? config.drizzlePixfrac : 1.0,
         registration_stars: config.registrationStars,
         fwhm_max: config.fwhmMax,
         auto_reject_frames: config.autoRejectFrames,
         field_correction: config.fieldCorrection,
         stack_workers: config.stackWorkers,
         allow_missing_xdrz: true,
         env_window_multiplier: config.envWindowMultiplier,
         env_epsilon: config.envEpsilon,
         env_power: config.envPower,
         r_floor: config.rFieldFloor,
         r_blur: config.rFieldBlur,
         r_mode: config.rFieldMode,
         r_window: config.rFieldWindow,
         r_contrast: config.rFieldContrast,
         ref_frames: config.referenceFrames
      }
   };
}

function executeDwtGroup(
   env, requestInterruption, cfg, requestFile, groupDirectory, groupName, groupSuffix, group )
{
   console.noteln( "* DWT-Drizzle: " + groupName );
   if ( !File.exists( cfg.executable ) )
   {
      console.criticalln( "** Error: Rust backend executable not found: " + cfg.executable );
      env.params.processLogger.addError( "Rust backend executable not found: " + cfg.executable );
      requestInterruption();
      return OperationBlockStatus.FAILED;
   }
   let resultFile = groupDirectory + "/dwt-result.json";
   let result = runExternalProcess( cfg.executable, [ "wbpp-pws", requestFile, resultFile ], function( progress )
   {
      dwtOperationBlock.groupDescription = groupName + " | " + progress;
      console.noteln( "* DWT-Drizzle " + progress );
      console.flush();
   } );
   if ( result.canceled )
      return OperationBlockStatus.CANCELED;
   if ( !result.ok )
   {
      console.criticalln( "** Error: DWT-Drizzle failed for " + groupName + "." );
      if ( result.stdout.length > 0 )
         console.writeln( result.stdout );
      if ( result.stderr.length > 0 )
         console.criticalln( result.stderr );
      env.params.processLogger.addError( "DWT-Drizzle failed for " + groupName + "." );
      requestInterruption();
      return OperationBlockStatus.FAILED;
   }
   if ( result.stdout.length > 0 )
      console.writeln( result.stdout );
   let resultJson;
   try
   {
      resultJson = JSON.parse( File.readTextFile( resultFile ) );
   }
   catch ( error )
   {
      console.criticalln( "** Error: Rust result metadata could not be read for " + groupName + "." );
      env.params.processLogger.addError( "Rust result metadata could not be read for " + groupName + "." );
      requestInterruption();
      return OperationBlockStatus.FAILED;
   }
   if ( resultJson.status != "ok" || !Array.isArray( resultJson.raster_shape )
      || resultJson.raster_shape.length != 2
      || !resultJson.raster_shape.every( value => Number.isInteger( value ) && value > 0 ) )
   {
      env.params.processLogger.addError( "Invalid Rust result metadata for " + groupName + "." );
      requestInterruption();
      return OperationBlockStatus.FAILED;
   }
   let outputWidth = resultJson.raster_shape[ 1 ];
   let outputHeight = resultJson.raster_shape[ 0 ];
   let integrated = resultJson.integrated_frames ?? resultJson.registered_frames;
   let frameSummary = "DWT-Drizzle integrated " + integrated + "/" + resultJson.frame_count
      + " frames for " + groupName + " (registered " + resultJson.registered_frames
      + ", rejected by throughput " + ( resultJson.quality_rejected_frames ?? 0 )
      + ", sharp reference " + resultJson.sharp_reference_frames + ")";
   env.params.processLogger.addMessage( frameSummary );
   if ( resultJson.field_corrected_frames > 0 )
   {
      let correctionSummary = "DWT-Drizzle field correction in " + resultJson.field_corrected_frames
         + " frame(s), median validation residual " + resultJson.field_median_residual_before.toFixed( 2 )
         + " -> " + resultJson.field_median_residual_after.toFixed( 2 ) + " px";
      console.noteln( "* " + correctionSummary );
      env.params.processLogger.addMessage( correctionSummary );
   }
   for ( let warning of ( resultJson.warnings || [] ) )
   {
      console.warningln( "** Warning: " + warning );
      env.params.processLogger.addWarning( warning );
   }
   if ( dwtInterruptionRequested() )
      return OperationBlockStatus.CANCELED;
   let outputFile = String( resultJson.output_raster );
   let outputWindow = readFloat32Window( outputFile, outputWidth, outputHeight );
   if ( outputWindow == null )
   {
      console.criticalln( "** Error: Rust PWS output could not be loaded for " + groupName + "." );
      env.params.processLogger.addError( "Rust PWS output could not be loaded for " + groupName + "." );
      requestInterruption();
      return OperationBlockStatus.FAILED;
   }
   if ( dwtInterruptionRequested() )
   {
      outputWindow.forceClose();
      return OperationBlockStatus.CANCELED;
   }
   outputWindow.mainView.id = "DWT_" + groupName.replace( /[^A-Za-z0-9_]/g, "_" );
   let masterDirectory = engine.outputDirectory + "/master";
   ensureDwtDirectory( masterDirectory );
   let outputBase = "master_dwt_" + groupName + "~" + groupSuffix;
   let outputPath = masterDirectory + "/" + outputBase + ".xisf";
   let autoCropPath = File.appendToName( outputPath, "_autocrop" );
   let transactionId = String( Date.now() ) + "-" + String( Math.floor( Math.random() * 1000000000 ) );
   let temporaryMasterPath = masterDirectory + "/"
      + outputBase + ".dwt-new-" + transactionId + ".xisf";
   dwtOperationBlock.groupDescription = groupName + " | Staging full master XISF";
   console.noteln( "* DWT-Drizzle staging full master XISF for " + groupName );
   console.flush();
   let saved = outputWindow.saveAs( temporaryMasterPath, false, false, true, false );
   if ( !saved )
   {
      outputWindow.forceClose();
      env.params.processLogger.addError( "DWT-Drizzle could not stage " + outputPath );
      requestInterruption();
      return OperationBlockStatus.FAILED;
   }
   console.noteln( "  staged output: <raw>" + temporaryMasterPath + "</raw>" );

   let autocropMask = null;
   if ( cfg.autoCrop )
   {
      dwtOperationBlock.groupDescription = groupName + " | Building autocrop coverage mask";
      console.noteln( "* DWT-Drizzle building autocrop coverage mask for " + groupName );
      console.flush();
      autocropMask = makeDwtAutocropMask(
         String( resultJson.output_coverage ),
         outputWidth,
         outputHeight,
         cfg.autoCropCoverage );
      if ( autocropMask == null )
      {
         outputWindow.forceClose();
         if ( File.exists( temporaryMasterPath ) )
            File.remove( temporaryMasterPath );
         let message = "DWT-Drizzle could not build an autocrop coverage mask for " + groupName + ".";
         console.criticalln( "** Error: " + message );
         env.params.processLogger.addError( message );
         requestInterruption();
         return OperationBlockStatus.FAILED;
      }
      console.noteln( "* DWT-Drizzle autocrop mask threshold "
         + autocropMask.threshold + " of " + autocropMask.maxCoverage
         + " covered frames for " + groupName );
   }
   outputWindow.forceClose();

   if ( autocropMask == null )
   {
      try
      {
         commitDwtOutputPair(
            temporaryMasterPath, outputPath, null, autoCropPath );
      }
      catch ( error )
      {
         let message = "DWT-Drizzle could not commit the full master for " + groupName
            + ": " + ( error.message || String( error ) );
         console.criticalln( "** Error: " + message );
         env.params.processLogger.addError( message );
         requestInterruption();
         return OperationBlockStatus.FAILED;
      }
      console.noteln( "  output: <raw>" + outputPath + "</raw>" );
      env.params.processLogger.addSuccess( "DWT-Drizzle PWS generated", outputPath );
   }

   cleanupDwtRasterFiles( groupDirectory );
   resultJson.dwt_master = outputPath;
   resultJson.dwt_master_status = autocropMask == null ? "committed" : "pending";
   resultJson.dwt_autocrop = null;
   resultJson.dwt_autocrop_status = autocropMask == null ? "disabled" : "pending";
   resultJson.dwt_crop_rect = null;
   resultJson.dwt_autocrop_mask = autocropMask == null ? null : {
      coverage_fraction: autocropMask.coverageFraction,
      coverage_threshold: autocropMask.threshold,
      coverage_maximum: autocropMask.maxCoverage
   };
   resultJson.dwt_raster_files_cleaned = true;
   try
   {
      File.writeTextFile( resultFile, JSON.stringify( resultJson, null, 2 ) + "\n" );
   }
   catch ( error )
   {
      console.warningln( "** Warning: cannot update DWT result metadata in <raw>"
         + resultFile + "</raw>: " + ( error.message || String( error ) ) );
   }

   if ( autocropMask == null && group && typeof group.setMasterFileName == "function" )
   {
      let masterType = cfg.drizzleEnabled ? BPP.MasterType.DRIZZLE : BPP.MasterType.MASTER_LIGHT;
      group.setMasterFileName( outputPath, masterType, BPP.MasterVariant.REGULAR );
   }
   let autocropProduct = null;
   if ( autocropMask != null )
   {
      autocropProduct = {
         groupName: groupName,
         group: group,
         referenceKey: group && group.__reference_frame__
            ? String( group.__reference_frame__ )
            : "group:" + ( group ? group.id : groupName ),
         masterPath: outputPath,
         autocropPath: autoCropPath,
         outputWidth: outputWidth,
         outputHeight: outputHeight,
         coverageMask: autocropMask,
         temporaryMasterPath: temporaryMasterPath,
         resultFile: resultFile,
         resultJson: resultJson,
         masterType: cfg.drizzleEnabled ? BPP.MasterType.DRIZZLE : BPP.MasterType.MASTER_LIGHT
      };
   }
   return {
      status: OperationBlockStatus.DONE,
      autocropProduct: autocropProduct
   };
}

function saveDwtAutocropProducts( env, requestInterruption, products )
{
   if ( products.length == 0 )
      return OperationBlockStatus.DONE;

   let groups = {};
   for ( let product of products )
   {
      let key = dwtPathKey( product.referenceKey );
      if ( !( key in groups ) )
         groups[ key ] = [];
      groups[ key ].push( product );
   }

   let saved = 0;
   let failed = 0;
   for ( let key of Object.keys( groups ) )
   {
      if ( dwtInterruptionRequested() )
         return OperationBlockStatus.CANCELED;
      let referenceProducts = groups[ key ];
      let outputWidth = referenceProducts[ 0 ].outputWidth;
      let outputHeight = referenceProducts[ 0 ].outputHeight;
      let commonMask = new Uint8Array( referenceProducts[ 0 ].coverageMask.bits.length );
      commonMask.set( referenceProducts[ 0 ].coverageMask.bits );
      let dimensionsMatch = true;
      for ( let i = 1; i < referenceProducts.length; ++i )
      {
         let product = referenceProducts[ i ];
         if ( product.outputWidth != outputWidth || product.outputHeight != outputHeight
            || product.coverageMask.bits.length != commonMask.length )
         {
            dimensionsMatch = false;
            break;
         }
         for ( let byteIndex = 0; byteIndex < commonMask.length; ++byteIndex )
            commonMask[ byteIndex ] &= product.coverageMask.bits[ byteIndex ];
      }
      if ( !dimensionsMatch )
      {
         let message = "DWT-Drizzle cannot build a common autocrop mask because channel dimensions differ for reference "
            + referenceProducts[ 0 ].referenceKey + ".";
         console.warningln( "** Warning: " + message );
         env.params.processLogger.addWarning( message );
         failed += referenceProducts.length;
         continue;
      }
      let common = findDwtLargestCoverageRectangle( commonMask, outputWidth, outputHeight );
      if ( common == null )
      {
         let message = "DWT-Drizzle common autocrop mask is empty for reference "
            + referenceProducts[ 0 ].referenceKey + ".";
         console.warningln( "** Warning: " + message );
         env.params.processLogger.addWarning( message );
         failed += referenceProducts.length;
         continue;
      }
      let cropText = "(" + common.x0 + "," + common.y0 + ")x("
         + common.x1 + "," + common.y1 + ")";
      console.noteln( "* DWT-Drizzle applying common channel-overlap autocrop region "
         + cropText + " to " + referenceProducts.length + " master(s)." );

      for ( let product of referenceProducts )
      {
         if ( dwtInterruptionRequested() )
            return OperationBlockStatus.CANCELED;
         let window = null;
         let cropMaskWindow = null;
         try
         {
            let windows = ImageWindow.open( product.temporaryMasterPath );
            if ( windows == null || windows.length == 0 || windows[ 0 ].isNull )
               throw new Error( "Cannot open " + product.temporaryMasterPath );
            window = windows[ 0 ];
            for ( let i = 1; i < windows.length; ++i )
               windows[ i ].forceClose();
            dwtOperationBlock.groupDescription = product.groupName + " | Saving autocrop XISF";
            cropMaskWindow = makeDwtCropMaskWindow(
               product.outputWidth, product.outputHeight, common );
            window.mainView.beginProcess();
            window.mainView.image.cropTo( common.x0, common.y0, common.x1, common.y1 );
            window.mainView.endProcess();
            let keywordName = BPP.Keywords && BPP.Keywords.AUTOCROP
               ? BPP.Keywords.AUTOCROP
               : "WBPPCROP";
            window.keywords = ( window.keywords || [] ).concat(
               new FITSKeyword( keywordName, cropText, "DWT-Drizzle Autocrop" ) );
            let transactionId = String( Date.now() ) + "-"
               + String( Math.floor( Math.random() * 1000000000 ) );
            let temporaryAutocropPath = File.appendToName( product.autocropPath,
               ".dwt-new-" + transactionId );
            engine.imageProcessor.writeImage(
               temporaryAutocropPath,
               [ window, cropMaskWindow ],
               [ "integration_autocrop", "crop_mask" ] );
            commitDwtOutputPair(
               product.temporaryMasterPath,
               product.masterPath,
               temporaryAutocropPath,
               product.autocropPath );

            product.resultJson.dwt_autocrop = product.autocropPath;
            product.resultJson.dwt_autocrop_status = "saved";
            product.resultJson.dwt_master_status = "committed";
            product.resultJson.dwt_crop_rect = {
               x0: common.x0,
               y0: common.y0,
               x1: common.x1,
               y1: common.y1,
               scope: "all-channel-overlap",
               channel_count: referenceProducts.length,
               coverage_fraction: product.coverageMask.coverageFraction,
               coverage_threshold: product.coverageMask.threshold,
               coverage_maximum: product.coverageMask.maxCoverage
            };
            File.writeTextFile(
               product.resultFile, JSON.stringify( product.resultJson, null, 2 ) + "\n" );
            if ( product.group && typeof product.group.setMasterFileName == "function" )
            {
               product.group.setMasterFileName(
                  product.masterPath, product.masterType, BPP.MasterVariant.REGULAR );
               product.group.setMasterFileName(
                  product.autocropPath, product.masterType, BPP.MasterVariant.CROPPED );
            }
            console.noteln( "  autocrop output: <raw>" + product.autocropPath + "</raw>" );
            env.params.processLogger.addSuccess(
               "DWT-Drizzle autocrop generated", product.autocropPath );
            ++saved;
         }
         catch ( error )
         {
            let message = "DWT-Drizzle could not save autocrop XISF for "
               + product.groupName + ": " + ( error.message || String( error ) );
            console.warningln( "** Warning: " + message );
            env.params.processLogger.addWarning( message );
            ++failed;
         }
         finally
         {
            if ( window != null )
               window.forceClose();
            if ( cropMaskWindow != null )
               cropMaskWindow.forceClose();
         }
      }
   }

   console.noteln( "* DWT-Drizzle autocrop products saved: " + saved
      + ", failed: " + failed );
   if ( failed > 0 )
   {
      requestInterruption();
      return OperationBlockStatus.FAILED;
   }
   return OperationBlockStatus.DONE;
}

function commitDwtOutputPair( masterSource, masterTarget, autocropSource, autocropTarget )
{
   let transactionId = String( Date.now() ) + "-"
      + String( Math.floor( Math.random() * 1000000000 ) );
   let masterBackup = masterTarget + ".dwt-old-" + transactionId;
   let autocropBackup = autocropTarget + ".dwt-old-" + transactionId;
   let markerPath = masterTarget + ".dwt-transaction.json";
   let masterBacked = false;
   let autocropBacked = false;
   let masterCommitted = false;
   let autocropCommitted = false;
   let cleanupFailed = false;
   try
   {
      File.writeTextFile( markerPath, JSON.stringify( {
         schema: 1,
         masterSource: masterSource,
         masterTarget: masterTarget,
         autocropSource: autocropSource,
         autocropTarget: autocropTarget,
         masterBackup: masterBackup,
         autocropBackup: autocropBackup,
         expectAutocrop: autocropSource != null
      }, null, 2 ) + "\n" );
      if ( File.exists( masterTarget ) )
      {
         File.move( masterTarget, masterBackup );
         masterBacked = true;
      }
      if ( File.exists( autocropTarget ) )
      {
         File.move( autocropTarget, autocropBackup );
         autocropBacked = true;
      }
      File.move( masterSource, masterTarget );
      masterCommitted = true;
      if ( autocropSource != null )
      {
         File.move( autocropSource, autocropTarget );
         autocropCommitted = true;
      }
   }
   catch ( error )
   {
      if ( masterCommitted && File.exists( masterTarget ) )
         File.remove( masterTarget );
      if ( autocropCommitted && File.exists( autocropTarget ) )
         File.remove( autocropTarget );
      if ( masterBacked && File.exists( masterBackup ) )
         File.move( masterBackup, masterTarget );
      if ( autocropBacked && File.exists( autocropBackup ) )
         File.move( autocropBackup, autocropTarget );
      if ( File.exists( masterSource ) )
         File.remove( masterSource );
      if ( autocropSource != null && File.exists( autocropSource ) )
         File.remove( autocropSource );
      if ( File.exists( markerPath ) )
         File.remove( markerPath );
      throw error;
   }
   if ( masterBacked && File.exists( masterBackup ) )
   {
      try
      {
         File.remove( masterBackup );
      }
      catch ( error )
      {
         cleanupFailed = true;
         console.warningln( "** Warning: cannot remove output backup <raw>"
            + masterBackup + "</raw>." );
      }
   }
   if ( autocropBacked && File.exists( autocropBackup ) )
   {
      try
      {
         File.remove( autocropBackup );
      }
      catch ( error )
      {
         cleanupFailed = true;
         console.warningln( "** Warning: cannot remove output backup <raw>"
            + autocropBackup + "</raw>." );
      }
   }
   if ( !cleanupFailed && File.exists( markerPath ) )
      File.remove( markerPath );
}

function readDwtConfiguration( engine, strictProject, reportWarnings = true )
{
   let scriptDirectory = dwtBuilderDirectory;
   let prefix = scriptDirectory.length > 0 ? scriptDirectory + "/" : "";
   let executableName = CoreApplication.platform == "Windows" ? "dwt-backend.exe" : "dwt-backend";
   let config = {
      executable: prefix + "bin/" + executableName,
      requestFile: "",
      useXdrzSeeds: false,
      excludeFrames: [],
      autoRejectFrames: true,
      fieldCorrection: true,
      drizzleEnabled: true,
      autoCrop: true,
      autoUpdate: true,
      rFieldMode: "max"
   };
   for ( let field of dwtNumericSettings() )
      config[ field.key ] = field.initial;
   applyDwtConfiguration( config, readDwtConfigObject( prefix + "dwt-backend.json", false, reportWarnings ) );
   if ( engine.outputDirectory )
      applyDwtConfiguration( config,
         readDwtConfigObject( engine.outputDirectory + "/DWT/dwt-backend.json", strictProject, reportWarnings ) );
   return config;
}

function saveDwtProjectSettings( engine, settings )
{
   let directory = engine.outputDirectory + "/DWT";
   let path = directory + "/dwt-backend.json";
   let project = readDwtConfigObject( path, true );
   ensureDwtDirectory( directory );
   for ( let key of Object.keys( settings ) )
      project[ key ] = settings[ key ];
   WBPPUtils.writeTextFileAtomically( path, JSON.stringify( project, null, 2 ) + "\n" );
}

function ensureDwtDirectory( path )
{
   if ( File.directoryExists( path ) )
      return;
   try
   {
      File.createDirectory( path, true );
   }
   catch ( error )
   {
      if ( !File.directoryExists( path ) )
         throw error;
   }
}

function readDwtConfigObject( configFile, strict, reportWarnings = true )
{
   if ( !File.exists( configFile ) )
      return {};
   try
   {
      let parsed = JSON.parse( File.readTextFile( configFile ).replace( /^\uFEFF/, "" ) );
      if ( parsed === null || typeof parsed != "object" || Array.isArray( parsed ) )
         throw new Error( "Expected a JSON object" );
      return parsed;
   }
   catch ( error )
   {
      let message = "Invalid DWT configuration in " + configFile + " (" + ( error.message || String( error ) ) + ")";
      if ( strict )
         throw new Error( message );
      if ( reportWarnings )
         console.warningln( "** Warning: " + message );
      return {};
   }
}

function applyDwtConfiguration( config, parsed )
{
   if ( parsed.executable )
      config.executable = parsed.executable;
   if ( parsed.requestFile )
      config.requestFile = parsed.requestFile;
   if ( typeof parsed.useXdrzSeeds == "boolean" )
      config.useXdrzSeeds = parsed.useXdrzSeeds;
   if ( typeof parsed.autoRejectFrames == "boolean" )
      config.autoRejectFrames = parsed.autoRejectFrames;
   if ( typeof parsed.fieldCorrection == "boolean" )
      config.fieldCorrection = parsed.fieldCorrection;
   if ( typeof parsed.drizzleEnabled == "boolean" )
      config.drizzleEnabled = parsed.drizzleEnabled;
   if ( typeof parsed.autoCrop == "boolean" )
      config.autoCrop = parsed.autoCrop;
   if ( typeof parsed.autoUpdate == "boolean" )
      config.autoUpdate = parsed.autoUpdate;
   if ( Array.isArray( parsed.excludeFrames ) )
      config.excludeFrames = parsed.excludeFrames.filter( path => typeof path == "string" && path.trim().length > 0 );
   if ( [ "max", "band", "ctn" ].indexOf( parsed.rFieldMode ) >= 0 )
      config.rFieldMode = parsed.rFieldMode;
   for ( let field of dwtNumericSettings() )
   {
      let value = parsed[ field.key ];
      if ( Number.isFinite( value ) && field.valid( value ) )
         config[ field.key ] = value;
   }
}

function dwtNumericSettings()
{
   return [
      { page: "Stack", key: "clarityExponent", label: "Clarity A", initial: 20, valid: v => v >= 0,
         hint: "Enter 0 or greater." },
      { page: "Stack", key: "rejectionSigma", label: "Rejection k", initial: 3.5, valid: v => v >= 0,
         hint: "Enter 0 or greater. Zero disables pixel rejection." },
      { page: "Stack", key: "registrationStars", label: "Catalog stars", initial: 240,
         valid: v => Number.isInteger( v ) && v >= 8 && v <= 4096, hint: "Enter 8 to 4096 stars per frame." },
      { page: "Stack", key: "frameLimit", label: "Frame limit", initial: 0,
         valid: v => Number.isSafeInteger( v ) && v >= 0, hint: "Use the first N active frames per WBPP group. Zero uses all." },
      { page: "Stack", key: "drizzleScale", label: "Drizzle scale", initial: 1, valid: v => v > 0,
         hint: "Enter a value greater than 0." },
      { page: "Stack", key: "drizzlePixfrac", label: "Pixfrac", initial: 1, valid: v => v > 0 && v <= 1,
         hint: "Enter a value greater than 0 and at most 1." },
      { page: "Stack", key: "fwhmMax", label: "FWHM limit (px)", initial: 0, valid: v => v >= 0,
         hint: "Reject frames above this FWHM. Zero disables the limit." },
      { page: "Stack", key: "referenceFrames", label: "Reference frames", initial: 0,
         valid: v => Number.isInteger( v ) && v >= 0 && v <= 64, hint: "Enter 0 to 64. Zero uses up to eight sharp frames." },
      { page: "Stack", key: "autoCropCoverage", label: "Minimum frame coverage", initial: 0,
         valid: v => v >= 0 && v <= 1,
         hint: "Zero includes every pixel with valid data. Higher values exclude partially covered edges before DWT intersects all channel masks and chooses the largest common rectangle." },
      { page: "PWS", key: "snrExponent", label: "SNR exponent B", initial: 2, valid: v => v >= 0,
         hint: "Enter 0 or greater." },
      { page: "PWS", key: "snrClip", label: "SNR weight clip", initial: 3, valid: v => v >= 0,
         hint: "Values at or below 1 disable clipping." },
      { page: "PWS", key: "detailSnr", label: "Detail SNR β", initial: 0, valid: v => true,
         hint: "Enter 1 for the Python GUI's bright-sky compensation." },
      { page: "PWS", key: "fluxPower", label: "Flux exponent", initial: 0, valid: v => true,
         hint: "Zero disables flux weighting." },
      { page: "PWS", key: "sharpWeight", label: "Global sharpness", initial: 0, valid: v => v >= 0,
         hint: "Enter an additional global clarity exponent. Zero disables it." },
      { page: "PWS", key: "rejectionFraction", label: "Max rejected fraction", initial: 1.0 / 3.0,
         valid: v => v >= 0 && v <= 1, hint: "Enter a fraction from 0 to 1." },
      { page: "PWS", key: "stackWorkers", label: "Stacking workers", initial: 0,
         valid: v => Number.isInteger( v ) && v >= 0 && v <= 8, hint: "Enter 0 to 8. Zero selects up to eight workers automatically." },
      { page: "R field", key: "rFieldBlur", label: "Blur σ (px)", initial: 0, valid: v => v >= 0 && v <= 20,
         hint: "Enter 0 to 20. A positive value uses a smoothed local-peak field." },
      { page: "R field", key: "rFieldFloor", label: "R floor", initial: 0, valid: v => v >= 0 && v <= 0.95,
         hint: "Enter a fraction from 0 to 0.95." },
      { page: "R field", key: "rFieldWindow", label: "Band-pass window", initial: 0, valid: v => v >= 0,
         hint: "Enter 0 or greater. Zero selects an automatic window." },
      { page: "R field", key: "rFieldContrast", label: "Contrast threshold", initial: 3, valid: v => v > 0.8,
         hint: "Enter a value greater than 0.8 for contrast-to-noise mode." },
      { page: "R field", key: "envWindowMultiplier", label: "Envelope window ×", initial: 2, valid: v => v > 0,
         hint: "Enter a positive window multiplier." },
      { page: "R field", key: "envEpsilon", label: "Envelope noise ε", initial: 16, valid: v => v >= 0,
         hint: "Enter 0 or greater." },
      { page: "R field", key: "envPower", label: "Envelope exponent", initial: 1, valid: v => v > 0,
         hint: "Enter a positive exponent." }
   ];
}

function sanitizeDwtName( value )
{
   return String( value ).replace( /[^A-Za-z0-9_.-]+/g, "_" );
}

function dwtPathKey( path )
{
   return String( path ).trim().replace( /\\/g, "/" ).toLowerCase();
}

function dwtSourceForFrame( frame )
{
   if ( !frame || !frame.fileItem )
      return undefined;
   let processed = frame.fileItem.processed && frame.fileItem.processed[ frame.associatedID ];
   if ( processed )
   {
      if ( processed[ BPP.FrameProcessingStep.DEBAYER ] )
         return processed[ BPP.FrameProcessingStep.DEBAYER ];
      if ( processed[ BPP.FrameProcessingStep.CALIBRATION ] )
         return processed[ BPP.FrameProcessingStep.CALIBRATION ];
   }
   let defaults = frame.fileItem.processed && frame.fileItem.processed[ BPP.Defaults.associatedId ];
   if ( defaults )
   {
      if ( defaults[ BPP.FrameProcessingStep.DEBAYER ] )
         return defaults[ BPP.FrameProcessingStep.DEBAYER ];
      if ( defaults[ BPP.FrameProcessingStep.CALIBRATION ] )
         return defaults[ BPP.FrameProcessingStep.CALIBRATION ];
   }
   return undefined;
}

function findDwtInsertionIndex()
{
   let operations = engine.operationQueue.operations;
   let lastRegistration = -1;
   let firstIntegration = operations.length;
   for ( let i = 0; i < operations.length; ++i )
   {
      let operation = operations[ i ] && operations[ i ].operation;
      if ( !operation || !operation.envForScript )
         continue;
      let info = operation.envForScript();
      if ( !info || !info.group || info.group.imageType != ImageType.Light )
         continue;
      let name = String( info.name || "" );
      if ( name == "Registration" )
         lastRegistration = i;
      if ( name == "Integration" || name == "FastIntegration"
         || name == "Drizzle Integration" )
         firstIntegration = Math.min( firstIntegration, i );
   }
   if ( lastRegistration >= 0 )
      return Math.min( lastRegistration + 1, firstIntegration );
   return firstIntegration;
}

function dwtInterruptionRequested()
{
   CoreApplication.processEvents();
   return engine.operationQueue ? engine.operationQueue.interruptionRequested : false;
}

function runExternalProcess( executable, args, onProgress )
{
   let process = new ExternalProcess;
   let stdout = "";
   let stderr = "";
   let started = false;
   let exitCode = null;
   let lastProgress = 0;

   function lineReader( append )
   {
      let pending = "";
      return function( chunk, finished )
      {
         let lines = ( pending + chunk ).split( "\n" );
         pending = lines.pop();
         if ( finished && pending.length > 0 )
         {
            lines.push( pending );
            pending = "";
         }
         for ( let line of lines )
         {
            line = line.replace( /\r$/, "" );
            let progress = /^\[DWT\] (\d+) (.*)$/.exec( line );
            if ( progress != null )
            {
               let sequence = Number( progress[ 1 ] );
               if ( sequence > lastProgress )
               {
                  lastProgress = sequence;
                  onProgress( progress[ 2 ] );
               }
            }
            else
               append( line + "\n" );
         }
      };
   }

   let readStdout = lineReader( line => { stdout += line; } );
   let readStderr = lineReader( line => { stderr += line; } );
   process.onStarted = () => { started = true; };
   process.onFinished = ( code ) => { exitCode = code; };
   process.onStandardOutputDataAvailable = () => { readStdout( String( process.stdout ), false ); };
   process.onStandardErrorDataAvailable = () => { readStderr( String( process.stderr ), false ); };

   try
   {
      if ( dwtInterruptionRequested() )
         return { canceled: true };
      if ( process.start( executable, args ) === false )
         return { ok: false, stdout: stdout, stderr: stderr };
      while ( process.isStarting || process.isRunning )
         if ( dwtInterruptionRequested() )
            return { canceled: true };
      if ( engine.operationQueue && engine.operationQueue.interruptionRequested )
         return { canceled: true };
      readStdout( String( process.stdout ), true );
      readStderr( String( process.stderr ), true );
      return { ok: started && exitCode === 0, stdout: stdout, stderr: stderr };
   }
   catch ( error )
   {
      if ( engine.operationQueue && engine.operationQueue.interruptionRequested )
         return { canceled: true };
      return { ok: false, stdout: stdout, stderr: stderr + error.message };
   }
   finally
   {
      if ( process.isStarting )
         process.waitForStarted( 250 );
      if ( process.isRunning )
      {
         process.terminate();
         process.waitForFinished( 250 );
      }
      if ( process.isStarting || process.isRunning )
      {
         process.kill();
         process.waitForFinished( 1000 );
      }
   }
}

function writeCalibratedFloat32( sourcePath, outputPath, width, height )
{
   let window = ImageWindow.open( sourcePath )[ 0 ];
   if ( window == null || window.isNull )
      return false;
   let image = window.mainView.image;
   if ( image.numberOfNominalChannels != 1 || image.width != width || image.height != height )
   {
      window.forceClose();
      return false;
   }
   image.resetSelections();
   image.selectedChannel = 0;
   let samples = new Float32Array( image.width * image.height );
   image.getSamples( samples );
   window.forceClose();
   let file = File.createFileForWriting( outputPath );
   file.write( samples );
   file.close();
   return true;
}

function readFloat32Window( sourcePath, width, height )
{
   if ( !File.exists( sourcePath ) )
      return null;
   let file = File.openFileForReading( sourcePath );
   let samples = file.read( DataType.Float32Array, width * height );
   file.close();
   let window = new ImageWindow( width, height, 1, 32, true, false, "DWT_PWS" );
   window.mainView.beginProcess( UndoFlag.NoSwapFile );
   window.mainView.image.setSamples( samples );
   window.mainView.endProcess();
   window.show();
   return window;
}

function makeDwtAutocropMask( coveragePath, width, height, coverageFraction )
{
   if ( !File.exists( coveragePath ) )
      return null;
   let file = File.openFileForReading( coveragePath );
   let coverage = file.read( DataType.Uint32Array, width * height );
   file.close();
   if ( coverage == null || coverage.length != width * height )
      return null;

   let maxCoverage = 0;
   for ( let i = 0; i < coverage.length; ++i )
      if ( coverage[ i ] > maxCoverage )
         maxCoverage = coverage[ i ];
   if ( maxCoverage == 0 )
      return null;

   let fraction = Number( coverageFraction );
   if ( !Number.isFinite( fraction ) )
      fraction = 0;
   fraction = Math.min( 1, Math.max( 0, fraction ) );
   let threshold = Math.max( 1, Math.ceil( maxCoverage * fraction ) );
   let bits = new Uint8Array( Math.ceil( coverage.length / 8 ) );
   for ( let i = 0; i < coverage.length; ++i )
      if ( coverage[ i ] >= threshold )
         bits[ i >> 3 ] |= 1 << ( i & 7 );
   fillDwtMaskGaps( bits, width, height, 9 );
   return {
      bits: bits,
      width: width,
      height: height,
      threshold: threshold,
      maxCoverage: maxCoverage,
      coverageFraction: fraction
   };
}

function fillDwtMaskGaps( bits, width, height, maxGap )
{
   let outside = markDwtMaskOutside( bits, width, height );
   let limit = Math.max( 1, Math.floor( maxGap ) );
   let horizontalGaps = new Uint8Array( bits.length );
   for ( let y = 0; y < height; ++y )
   {
      let rowOffset = y * width;
      let runStart = -1;
      for ( let x = 0; x <= width; ++x )
      {
         let index = rowOffset + x;
         let valid = x < width && ( bits[ index >> 3 ] & ( 1 << ( index & 7 ) ) );
         if ( !valid )
         {
            if ( runStart < 0 )
               runStart = x;
            continue;
         }
         if ( runStart > 0 && x < width && x - runStart <= limit )
            for ( let fill = runStart; fill < x; ++fill )
            {
               let fillIndex = rowOffset + fill;
               horizontalGaps[ fillIndex >> 3 ] |= 1 << ( fillIndex & 7 );
            }
         runStart = -1;
      }
   }

   let verticalGaps = new Uint8Array( bits.length );
   let runStarts = new Int32Array( width );
   runStarts.fill( -1 );
   for ( let y = 0; y <= height; ++y )
   {
      let rowOffset = y * width;
      for ( let x = 0; x < width; ++x )
      {
         let index = rowOffset + x;
         let valid = y < height && ( bits[ index >> 3 ] & ( 1 << ( index & 7 ) ) );
         if ( !valid )
         {
            if ( runStarts[ x ] < 0 )
               runStarts[ x ] = y;
            continue;
         }
         let start = runStarts[ x ];
         if ( start > 0 && y < height && y - start <= limit )
            for ( let fill = start; fill < y; ++fill )
            {
               let fillIndex = fill * width + x;
               verticalGaps[ fillIndex >> 3 ] |= 1 << ( fillIndex & 7 );
            }
         runStarts[ x ] = -1;
      }
   }
   for ( let i = 0; i < bits.length; ++i )
      bits[ i ] |= horizontalGaps[ i ] & verticalGaps[ i ] & ~outside[ i ];
}

function markDwtMaskOutside( bits, width, height )
{
   let outside = new Uint8Array( bits.length );
   let stackX = [];
   let stackY = [];

   function invalid( x, y )
   {
      let index = y * width + x;
      return !( bits[ index >> 3 ] & ( 1 << ( index & 7 ) ) );
   }

   function alreadyOutside( x, y )
   {
      let index = y * width + x;
      return !!( outside[ index >> 3 ] & ( 1 << ( index & 7 ) ) );
   }

   function seed( x, y )
   {
      if ( x < 0 || x >= width || y < 0 || y >= height
         || !invalid( x, y ) || alreadyOutside( x, y ) )
         return;
      let left = x;
      let right = x;
      while ( left > 0 && invalid( left - 1, y ) )
         --left;
      while ( right + 1 < width && invalid( right + 1, y ) )
         ++right;
      for ( let fill = left; fill <= right; ++fill )
      {
         let index = y * width + fill;
         outside[ index >> 3 ] |= 1 << ( index & 7 );
      }
      for ( let adjacentY of [ y - 1, y + 1 ] )
      {
         if ( adjacentY < 0 || adjacentY >= height )
            continue;
         let inRun = false;
         for ( let adjacentX = left; adjacentX <= right; ++adjacentX )
         {
            let candidate = invalid( adjacentX, adjacentY )
               && !alreadyOutside( adjacentX, adjacentY );
            if ( candidate && !inRun )
            {
               stackX.push( adjacentX );
               stackY.push( adjacentY );
            }
            inRun = candidate;
         }
      }
   }

   for ( let x = 0; x < width; ++x )
   {
      seed( x, 0 );
      seed( x, height - 1 );
   }
   for ( let y = 0; y < height; ++y )
   {
      seed( 0, y );
      seed( width - 1, y );
   }
   while ( stackX.length > 0 )
   {
      let y = stackY.pop();
      let x = stackX.pop();
      seed( x, y );
   }
   return outside;
}

function findDwtLargestCoverageRectangle( bits, width, height )
{
   let columnHeights = new Uint32Array( width );
   let stackStarts = new Uint32Array( width + 1 );
   let stackHeights = new Uint32Array( width + 1 );
   let bestArea = 0;
   let best = null;

   for ( let y = 0; y < height; ++y )
   {
      let rowOffset = y * width;
      for ( let x = 0; x < width; ++x )
      {
         let index = rowOffset + x;
         if ( bits[ index >> 3 ] & ( 1 << ( index & 7 ) ) )
            ++columnHeights[ x ];
         else
            columnHeights[ x ] = 0;
      }

      let stackSize = 0;
      for ( let x = 0; x <= width; ++x )
      {
         let current = x < width ? columnHeights[ x ] : 0;
         let start = x;
         while ( stackSize > 0 && stackHeights[ stackSize - 1 ] >= current )
         {
            --stackSize;
            let heightValue = stackHeights[ stackSize ];
            let startValue = stackStarts[ stackSize ];
            let area = heightValue * ( x - startValue );
            if ( area > bestArea )
            {
               bestArea = area;
               best = {
                  x0: startValue,
                  y0: y - heightValue + 1,
                  x1: x,
                  y1: y + 1
               };
            }
            start = startValue;
         }
         if ( current > 0 )
         {
            stackStarts[ stackSize ] = start;
            stackHeights[ stackSize ] = current;
            ++stackSize;
         }
      }
   }

   if ( best == null || bestArea == 0 )
      return null;
   return best;
}

function makeDwtCropMaskWindow( width, height, cropRect )
{
   let window = new ImageWindow( width, height, 1, 8, false, false, "crop_mask" );
   window.mainView.beginProcess( UndoFlag.NoSwapFile );
   let pixels = new Uint8Array( window.mainView.image.pixelData() );
   pixels.fill( 0 );
   for ( let y = cropRect.y0; y < cropRect.y1; ++y )
   {
      pixels[ y * width + cropRect.x0 ] = 255;
      pixels[ y * width + cropRect.x1 - 1 ] = 255;
   }
   for ( let x = cropRect.x0; x < cropRect.x1; ++x )
   {
      pixels[ cropRect.y0 * width + x ] = 255;
      pixels[ ( cropRect.y1 - 1 ) * width + x ] = 255;
   }
   window.mainView.endProcess();
   return window;
}

function cleanupDwtRasterFiles( groupDirectory )
{
   if ( !File.directoryExists( groupDirectory ) )
      return;
   let files = [];
   try
   {
      files = files.concat( File.searchDirectory( groupDirectory + "/*.f32le", false ) );
      files = files.concat( File.searchDirectory( groupDirectory + "/*.u32le", false ) );
   }
   catch ( error )
   {
      console.warningln( "** Warning: cannot enumerate DWT raster files in "
         + groupDirectory + ": " + ( error.message || String( error ) ) );
      return;
   }
   for ( let path of files )
   {
      try
      {
         if ( File.exists( path ) )
            File.remove( path );
      }
      catch ( error )
      {
         console.warningln( "** Warning: cannot remove DWT raster file <raw>"
            + path + "</raw>: " + ( error.message || String( error ) ) );
      }
   }
}

function recoverDwtStagedProducts( masterDirectory )
{
   if ( !File.directoryExists( masterDirectory ) )
      return;
   let markers = [];
   let staged = [];
   let backups = [];
   try
   {
      markers = File.searchDirectory( masterDirectory + "/*.dwt-transaction.json", false );
      staged = File.searchDirectory( masterDirectory + "/*.dwt-new-*", false );
      backups = File.searchDirectory( masterDirectory + "/*.dwt-old-*", false );
   }
   catch ( error )
   {
      console.warningln( "** Warning: cannot inspect DWT staged products in "
         + masterDirectory + ": " + ( error.message || String( error ) ) );
      return;
   }
   for ( let marker of markers )
      recoverDwtOutputTransaction( marker );
   for ( let path of staged )
   {
      try
      {
         if ( File.exists( path ) )
            File.remove( path );
      }
      catch ( error )
      {
         console.warningln( "** Warning: cannot remove staged DWT product <raw>"
            + path + "</raw>." );
      }
   }
   for ( let backup of backups )
   {
      if ( !File.exists( backup ) )
         continue;
      let marker = backup.lastIndexOf( ".dwt-old-" );
      if ( marker < 0 )
         continue;
      let target = backup.substring( 0, marker );
      try
      {
         if ( File.exists( target ) )
            File.remove( backup );
         else
            File.move( backup, target );
      }
      catch ( error )
      {
         console.warningln( "** Warning: cannot recover DWT output backup <raw>"
            + backup + "</raw>." );
      }
   }
}

function recoverDwtOutputTransaction( markerPath )
{
   let transaction;
   try
   {
      transaction = JSON.parse( File.readTextFile( markerPath ) );
   }
   catch ( error )
   {
      console.warningln( "** Warning: cannot read DWT output transaction <raw>"
         + markerPath + "</raw>." );
      return;
   }
   try
   {
      let masterMoved = !File.exists( transaction.masterSource )
         && File.exists( transaction.masterTarget );
      let autocropMoved = !transaction.expectAutocrop
         || ( transaction.autocropSource != null
            && !File.exists( transaction.autocropSource )
            && File.exists( transaction.autocropTarget ) );
      let complete = masterMoved && autocropMoved;
      if ( !complete )
      {
         if ( !File.exists( transaction.masterSource )
            && File.exists( transaction.masterTarget ) )
            File.remove( transaction.masterTarget );
         if ( transaction.expectAutocrop && transaction.autocropSource != null
            && !File.exists( transaction.autocropSource )
            && File.exists( transaction.autocropTarget ) )
            File.remove( transaction.autocropTarget );
         if ( File.exists( transaction.masterBackup ) )
            File.move( transaction.masterBackup, transaction.masterTarget );
         if ( File.exists( transaction.autocropBackup ) )
            File.move( transaction.autocropBackup, transaction.autocropTarget );
      }
      if ( File.exists( transaction.masterBackup ) )
         File.remove( transaction.masterBackup );
      if ( File.exists( transaction.autocropBackup ) )
         File.remove( transaction.autocropBackup );
      if ( File.exists( transaction.masterSource ) )
         File.remove( transaction.masterSource );
      if ( transaction.autocropSource != null
         && File.exists( transaction.autocropSource ) )
         File.remove( transaction.autocropSource );
      File.remove( markerPath );
   }
   catch ( error )
   {
      console.warningln( "** Warning: cannot recover DWT output transaction <raw>"
         + markerPath + "</raw>: " + ( error.message || String( error ) ) );
   }
}

function runDwtUpdatePhase( env, phase )
{
   if ( CoreApplication.platform != "Windows" )
      return;
   if ( !dwtBuilderDirectory )
      return;
   let scriptDirectory = dwtBuilderDirectory;
   let prefix = scriptDirectory.length > 0 ? scriptDirectory + "/" : "";
   let updateScript = prefix + "update.ps1";
   if ( !File.exists( updateScript ) )
      return;

   let systemRoot = String( System.getEnvironmentVariable( "SystemRoot" ) || "C:/Windows" );
   let shell = systemRoot.replace( /\\/g, "/" ) + "/System32/WindowsPowerShell/v1.0/powershell.exe";
   if ( !File.exists( shell ) )
   {
      console.warningln( "** Warning: DWT-Drizzle updater cannot find Windows PowerShell." );
      return;
   }
   console.noteln( "* DWT-Drizzle update phase: " + phase );
   console.flush();
   let updateArguments = [
         "-NoLogo",
         "-NoProfile",
         "-ExecutionPolicy",
         "Bypass",
         "-File",
         updateScript,
         "-ScriptsDirectory",
         scriptDirectory,
         "-Mode",
         phase
      ];
   let result = phase == "Apply"
      ? runDwtUpdateProcessSync( shell, updateArguments )
      : runExternalProcess(
         shell,
         updateArguments,
         progress => console.noteln( "* DWT-Drizzle update: " + progress ) );
   if ( result.canceled )
      return;
   for ( let line of String( result.stdout || "" ).split( /\r?\n/ ) )
      if ( line.length > 0 )
         console.noteln( line );
   for ( let line of String( result.stderr || "" ).split( /\r?\n/ ) )
      if ( line.length > 0 )
         console.warningln( line );
   if ( !result.ok )
   {
      let message = "DWT-Drizzle self-update " + phase + " failed. "
         + "The current installed version remains usable.";
      console.warningln( "** Warning: " + message );
      env.params.processLogger.addWarning( message );
   }
   console.flush();
}

function runDwtUpdateProcessSync( executable, args )
{
   let process = new ExternalProcess;
   try
   {
      if ( process.start( executable, args ) === false )
         return { ok: false, stdout: "", stderr: "Cannot start the DWT update helper." };
      if ( !process.waitForStarted( 60000 ) )
      {
         stopDwtUpdateProcess( process );
         return { ok: false, stdout: String( process.stdout ), stderr: String( process.stderr ) };
      }
      if ( !process.waitForFinished( -1 ) )
      {
         stopDwtUpdateProcess( process );
         return { ok: false, stdout: String( process.stdout ), stderr: String( process.stderr ) };
      }
      return {
         ok: process.exitStatus == ProcessExitStatus.Normal && process.exitCode === 0,
         stdout: String( process.stdout ),
         stderr: String( process.stderr )
      };
   }
   catch ( error )
   {
      stopDwtUpdateProcess( process );
      return {
         ok: false,
         stdout: String( process.stdout ),
         stderr: String( process.stderr ) + ( error.message || String( error ) )
      };
   }
}

function stopDwtUpdateProcess( process )
{
   if ( process.isStarting )
      process.waitForStarted( 250 );
   if ( process.isRunning )
   {
      process.terminate();
      process.waitForFinished( 1000 );
   }
   if ( process.isStarting || process.isRunning )
   {
      process.kill();
      process.waitForFinished( 1000 );
   }
}
