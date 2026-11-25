// Select this Pipeline Builder to edit DWT settings before WBPP processing.
{
   function editDwtSettings( config, numericSettings, saveSettings )
   {
      let dialog = new Dialog;
      dialog.windowTitle = "DWT-Drizzle (Rust) Settings";

      let fields = new VerticalSizer;
      fields.spacing = 4;
      let labels = [];
      function addField( title, control )
      {
         let label = new Label( dialog );
         label.text = title;
         labels.push( label );
         let row = new HorizontalSizer;
         row.spacing = 8;
         row.add( label );
         row.add( control, 100 );
         fields.add( row );
      }

      let numericFields = numericSettings.map( function( field )
      {
         let edit = new Edit( dialog );
         edit.text = String( config[ field.key ] );
         edit.toolTip = field.hint;
         addField( field.label, edit );
         return { field: field, edit: edit };
      } );

      let modes = [ "max", "band", "ctn" ];
      let mode = new ComboBox( dialog );
      mode.addItem( "Local peak (max)" );
      mode.addItem( "Band-pass (band)" );
      mode.addItem( "Contrast to noise (ctn)" );
      mode.currentItem = modes.indexOf( config.rFieldMode );
      addField( "R field mode", mode );
      let labelWidth = Math.max( ...labels.map( label => label.font.width( label.text ) ) );
      for ( let label of labels )
         label.setFixedWidth( labelWidth );

      let seeds = new CheckBox( dialog );
      seeds.text = "Use existing XDRZ files as registration seeds";
      seeds.checked = config.useXdrzSeeds;

      let excluded = new TextBox( dialog );
      excluded.setScaledMinHeight( 72 );
      function setExcludedPaths( paths )
      {
         excluded.text = "<raw>" + Array.from( new Set( paths ) ).join( "\n" ) + "</raw>";
      }
      setExcludedPaths( config.excludeFrames );
      function excludedPaths()
      {
         let paths = excluded.text.split( /\r?\n/ ).map( path => path.trim() ).filter( path => path.length > 0 );
         return Array.from( new Set( paths ) );
      }

      let excludedLabel = new Label( dialog );
      excludedLabel.text = "Excluded frames (original or calibrated paths, one per line)";
      let addFiles = new PushButton( dialog );
      addFiles.text = "Add files...";
      addFiles.onClick = function()
      {
         let picker = new OpenFileDialog;
         picker.caption = "Select frames to exclude from DWT-Drizzle";
         picker.multipleSelections = true;
         if ( picker.execute() )
         {
            setExcludedPaths( excludedPaths().concat( picker.fileNames ) );
         }
      };
      let excludedRow = new HorizontalSizer;
      excludedRow.spacing = 8;
      excludedRow.add( excludedLabel );
      excludedRow.addStretch();
      excludedRow.add( addFiles );

      let status = new Label( dialog );
      status.text = "Settings are saved in the WBPP output directory and apply to all DWT groups.";
      status.wordWrapping = true;
      let confirm = new PushButton( dialog );
      confirm.text = "Save and continue";
      confirm.defaultButton = true;
      confirm.onClick = function()
      {
         let settings = {};
         for ( let entry of numericFields )
         {
            let text = entry.edit.text.trim();
            let value = Number( text );
            if ( text.length == 0 || !Number.isFinite( value ) || !entry.field.valid( value ) )
            {
               status.text = entry.field.label + ". " + entry.field.hint;
               entry.edit.hasFocus = true;
               return;
            }
            settings[ entry.field.key ] = value;
         }
         settings.rFieldMode = modes[ mode.currentItem ];
         settings.useXdrzSeeds = seeds.checked;
         settings.excludeFrames = excludedPaths();
         try
         {
            saveSettings( settings );
         }
         catch ( error )
         {
            status.text = "Could not save project settings. See the Process Console.";
            console.criticalln( "** Error saving DWT project settings: " + ( error.message || String( error ) ) );
            console.flush();
            return;
         }
         Object.assign( config, settings );
         dialog.ok();
      };

      let cancel = new PushButton( dialog );
      cancel.text = "Cancel run";
      cancel.onClick = function() { dialog.cancel(); };
      let buttons = new HorizontalSizer;
      buttons.spacing = 8;
      buttons.addStretch();
      buttons.add( confirm );
      buttons.add( cancel );

      dialog.sizer = new VerticalSizer;
      dialog.sizer.margin = 12;
      dialog.sizer.spacing = 8;
      dialog.sizer.add( fields );
      dialog.sizer.add( seeds );
      dialog.sizer.add( excludedRow );
      dialog.sizer.add( excluded, 100 );
      dialog.sizer.add( status );
      dialog.sizer.add( buttons );
      dialog.setScaledMinWidth( 500 );
      dialog.adjustToContents();
      return dialog.execute() == StdDialogCode.Ok;
   }

   let scriptPath = engine.pipelineBuilderScriptFile;
   let directory = File.extractDrive( scriptPath ) + File.extractDirectory( scriptPath );
   eval( File.readTextFile( directory + "/pipeline-builder.js" ) );
}
