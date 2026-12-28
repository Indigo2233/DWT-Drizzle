// Stable WBPP Pipeline Builder entry point for DWT-Drizzle.
// Select this file from the PixInsight scripts root:
//   DWT-Drizzle-pipeline-builder-ui.js

{
   let scriptPath = engine.pipelineBuilderScriptFile;
   let scriptsRoot = File.extractDrive( scriptPath ) + File.extractDirectory( scriptPath );
   let installDirectory = scriptsRoot + "/DWT-Drizzle";
   let recoveryScript = scriptsRoot + "/DWT-Drizzle-recover.ps1";
   let transactionMarker = scriptsRoot + "/.DWT-Drizzle-install-transaction.json";

   function readDwtAutoUpdateSetting( path, current )
   {
      if ( !File.exists( path ) )
         return current;
      try
      {
         let text = String( File.readTextFile( path ) ).replace( /^\uFEFF/, "" );
         let parsed = JSON.parse( text );
         if ( parsed != null && typeof parsed.autoUpdate == "boolean" )
            return parsed.autoUpdate;
      }
      catch ( error )
      {
         console.warningln( "** Warning: cannot read DWT-Drizzle update setting <raw>"
            + path + "</raw>: " + ( error.message || String( error ) ) );
      }
      return current;
   }

   function dwtAutoUpdateEnabled()
   {
      let enabled = true;
      enabled = readDwtAutoUpdateSetting( installDirectory + "/dwt-backend.json", enabled );
      if ( engine.outputDirectory )
         enabled = readDwtAutoUpdateSetting(
            engine.outputDirectory + "/DWT/dwt-backend.json", enabled );
      return enabled;
   }

   function runDwtUpdatePreflight()
   {
      if ( CoreApplication.platform != "Windows" || !dwtAutoUpdateEnabled() )
         return;
      let updateScript = installDirectory + "/update.ps1";
      if ( !File.exists( updateScript ) )
         return;
      let systemRoot = String( System.getEnvironmentVariable( "SystemRoot" ) || "C:/Windows" );
      let shell = systemRoot.replace( /\\/g, "/" )
         + "/System32/WindowsPowerShell/v1.0/powershell.exe";
      if ( !File.exists( shell ) )
      {
         console.warningln( "** Warning: DWT-Drizzle updater cannot find Windows PowerShell." );
         return;
      }
      console.noteln( "* DWT-Drizzle update preflight" );
      console.flush();
      for ( let phase of [ "Prepare", "Apply" ] )
      {
         let process = new ExternalProcess;
         try
         {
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
               installDirectory,
               "-Mode",
               phase
            ];
            if ( process.start( shell, updateArguments ) === false )
               throw new Error( "Cannot start the DWT update helper." );
            if ( !process.waitForStarted( 60000 ) || !process.waitForFinished( -1 ) )
               throw new Error( "The DWT update helper did not finish." );
            for ( let line of String( process.stdout || "" ).split( /\r?\n/ ) )
               if ( line.length > 0 )
                  console.noteln( line );
            for ( let line of String( process.stderr || "" ).split( /\r?\n/ ) )
               if ( line.length > 0 )
                  console.warningln( line );
            if ( process.exitStatus != ProcessExitStatus.Normal || process.exitCode !== 0 )
               throw new Error( String( process.stderr || "DWT update helper failed." ) );
         }
         catch ( error )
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
            console.warningln( "** Warning: DWT-Drizzle self-update " + phase
               + " failed. The current installed version remains active. "
               + ( error.message || String( error ) ) );
            console.flush();
            return;
         }
      }
      console.flush();
   }

   if ( CoreApplication.platform == "Windows"
      && File.exists( recoveryScript )
      && ( !File.directoryExists( installDirectory ) || File.exists( transactionMarker ) ) )
   {
      let systemRoot = String( System.getEnvironmentVariable( "SystemRoot" ) || "C:/Windows" );
      let shell = systemRoot.replace( /\\/g, "/" )
         + "/System32/WindowsPowerShell/v1.0/powershell.exe";
      let process = new ExternalProcess;
      try
      {
         process.start( shell, [
            "-NoLogo",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            recoveryScript,
            "-ScriptsDirectory",
            scriptsRoot
         ] );
         if ( !process.waitForStarted( 60000 ) || !process.waitForFinished( -1 ) )
            throw new Error( "The installation recovery helper did not finish." );
         let output = String( process.stdout || "" );
         if ( output.length > 0 )
            console.writeln( output );
         if ( process.exitStatus != ProcessExitStatus.Normal || process.exitCode !== 0 )
            throw new Error( String( process.stderr || "Installation recovery failed." ) );
      }
      catch ( error )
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
         throw error;
      }
   }

   runDwtUpdatePreflight();

   let builderUi = installDirectory + "/pipeline-builder-ui.js";
   if ( !File.exists( builderUi ) )
      throw new Error( "DWT-Drizzle is not installed at " + installDirectory );
   let selectedBuilder = engine.pipelineBuilderScriptFile;
   try
   {
      engine.pipelineBuilderScriptFile = builderUi;
      eval( File.readTextFile( builderUi ) );
   }
   finally
   {
      engine.pipelineBuilderScriptFile = selectedBuilder;
   }
}
