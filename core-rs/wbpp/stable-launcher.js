// Stable WBPP Pipeline Builder entry point for DWT-Drizzle.
// Select this file from the PixInsight scripts root:
//   DWT-Drizzle-pipeline-builder-ui.js

{
   let scriptPath = engine.pipelineBuilderScriptFile;
   let scriptsRoot = File.extractDrive( scriptPath ) + File.extractDirectory( scriptPath );
   let installDirectory = scriptsRoot + "/DWT-Drizzle";
   let recoveryScript = scriptsRoot + "/DWT-Drizzle-recover.ps1";
   let transactionMarker = scriptsRoot + "/.DWT-Drizzle-install-transaction.json";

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
