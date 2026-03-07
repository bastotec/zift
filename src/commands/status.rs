use anyhow::Result;
use std::path::Path;

use crate::registry::ProjectRegistry;
pub async fn run(path: &Path) -> Result<()> {
    // Show all registered projects
    print_registered_projects()?;
    println!();

    // Show local index status for the given path
    print_local_index_status(path)?;

    Ok(())
}

fn print_registered_projects() -> Result<()> {
    let registry = ProjectRegistry::load()?;

    println!("Registered Projects ({})", registry.projects.len());
    println!("────────────────────");

    if registry.projects.is_empty() {
        println!("  No projects registered.");
        println!("  Projects register automatically on first query.");
        println!("  Use 'zift add <path> --sync' to pre-index explicitly.");
        return Ok(());
    }

    for project_path in &registry.projects {
        let path_display = if project_path.to_string_lossy().len() > 50 {
            format!(
                "...{}",
                &project_path.to_string_lossy()[project_path.to_string_lossy().len() - 47..]
            )
        } else {
            project_path.display().to_string()
        };

        println!("  {}", path_display);
    }

    Ok(())
}

fn print_local_index_status(path: &Path) -> Result<()> {
    let path = match crate::registry::resolve_project_path(path) {
        Ok(p) => p,
        Err(_) => {
            println!("Local Index: path not found");
            return Ok(());
        }
    };

    println!("Local Index ({})", path.display());
    println!("───────────");

    let store = match crate::store::VectorStore::open(&path) {
        Ok(s) => s,
        Err(_) => {
            println!("  No index found.");
            println!("  Run a query here to build one automatically.");
            return Ok(());
        }
    };

    if !store.has_index()? {
        println!("  No index found.");
        println!("  Run a query here to build one automatically.");
        return Ok(());
    }

    let stats = store.stats()?;

    println!("  Files indexed: {}", stats.total_files);
    println!("  Total chunks:  {}", stats.total_chunks);
    println!("  Model:         {}", stats.model_name);
    println!("  Dimension:     {}", stats.dimension);
    println!("  Last updated:  {}", stats.last_updated);

    // Check for stale files
    let stale_files = store.get_stale_files(&path)?;
    if !stale_files.is_empty() {
        println!();
        println!(
            "  ⚠️  {} files are stale. They will be re-indexed on next query.",
            stale_files.len()
        );
    }

    Ok(())
}
