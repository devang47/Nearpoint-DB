//! OS interfaces std doesn't expose. The project targets one Mac mini
//! (AGENTS.md); the Linux versions exist so the server runs in a
//! container (docs/adr/0015), and benchmarks stay macOS only.

use std::io;
#[cfg(target_os = "macos")]
use std::mem::MaybeUninit;

/// High-water marks of this process's memory use, in bytes.
#[derive(Debug, Clone, Copy)]
pub struct PeakMemory {
    /// Peak resident set. Includes clean mmap'd file pages the OS can drop.
    pub rss: u64,
    /// Peak phys_footprint: what macOS memory pressure (and Activity
    /// Monitor's "Memory" column) counts. The 10 GB budget is against this.
    pub phys_footprint: u64,
}

#[cfg(target_os = "macos")]
pub fn peak_memory() -> io::Result<PeakMemory> {
    let mut ru = MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: `ru` is a valid out-pointer to a `rusage`; on success the
    // kernel has written all of it.
    let ru = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) != 0 {
            return Err(io::Error::last_os_error());
        }
        ru.assume_init()
    };

    Ok(PeakMemory {
        rss: ru.ru_maxrss as u64, // bytes on macOS (KiB on Linux)
        phys_footprint: rusage_info()?.ri_lifetime_max_phys_footprint,
    })
}

/// This process's phys_footprint now, in bytes (what the 10 GB budget and
/// `--memory-limit-mib` are measured against).
#[cfg(target_os = "macos")]
pub fn phys_footprint() -> io::Result<u64> {
    Ok(rusage_info()?.ri_phys_footprint)
}

#[cfg(target_os = "macos")]
fn rusage_info() -> io::Result<libc::rusage_info_v4> {
    let mut info = MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: RUSAGE_INFO_V4 tells the kernel the buffer is a
    // `rusage_info_v4`, which is exactly what `info` holds; on success it
    // has written all of it.
    unsafe {
        if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(info.assume_init())
    }
}

/// Sets `F_NOCACHE` on `f`: reads through it bypass the unified buffer
/// cache, so a benchmark streaming a dataset file doesn't evict the pages
/// it is measuring.
#[cfg(target_os = "macos")]
pub fn set_nocache(f: &std::fs::File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: `f` owns a valid open descriptor for the duration of the
    // call; F_NOCACHE takes an int argument and changes no memory of ours.
    if unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Linux has no phys_footprint. The closest match is anonymous memory,
/// resident or swapped: like phys_footprint it leaves out clean file
/// pages. Its peak isn't tracked, so `phys_footprint` here is the peak
/// RSS, which can overstate it by the mapped segment pages.
#[cfg(target_os = "linux")]
pub fn peak_memory() -> io::Result<PeakMemory> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let rss = status_bytes(&status, "VmHWM")?;
    Ok(PeakMemory {
        rss,
        phys_footprint: rss,
    })
}

/// Anonymous memory of this process now, resident or swapped, in bytes.
#[cfg(target_os = "linux")]
pub fn phys_footprint() -> io::Result<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    Ok(status_bytes(&status, "RssAnon")? + status_bytes(&status, "VmSwap")?)
}

/// `F_NOCACHE` has no Linux equivalent for plain reads. An error, not a
/// no-op: a benchmark that needs it would report wrong numbers.
#[cfg(target_os = "linux")]
pub fn set_nocache(_: &std::fs::File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "uncached reads (F_NOCACHE) need macOS",
    ))
}

/// The value of `key` in `/proc/self/status` text (`VmHWM:   1234 kB`).
#[cfg(any(target_os = "linux", test))]
fn status_bytes(status: &str, key: &str) -> io::Result<u64> {
    status
        .lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))
        .and_then(|v| v.trim().strip_suffix(" kB")?.parse::<u64>().ok())
        .map(|kib| kib << 10)
        .ok_or_else(|| io::Error::other(format!("no {key} in /proc/self/status")))
}

#[cfg(test)]
mod status_tests {
    use super::*;

    #[test]
    fn reads_proc_status_fields() {
        let s = "Name:\tserver\nVmHWM:\t    2048 kB\nRssAnon:\t      16 kB\nVmSwap:\t       0 kB\n";
        assert_eq!(status_bytes(s, "VmHWM").unwrap(), 2048 << 10);
        assert_eq!(status_bytes(s, "VmSwap").unwrap(), 0);
        assert!(status_bytes(s, "Rss").is_err()); // not a prefix match
        assert!(status_bytes(s, "VmPeak").is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_memory_grows_with_touched_allocation() {
        const MB: u64 = 1 << 20;
        let buf = vec![1u8; 64 * MB as usize];
        std::hint::black_box(&buf);
        assert!(phys_footprint().unwrap() >= 64 * MB);
        assert!(peak_memory().unwrap().rss >= 64 * MB);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn peak_grows_with_touched_allocation() {
        const MB: u64 = 1 << 20;
        let before = peak_memory().unwrap();
        // Nonzero fill so every page is written, not lazily zero-mapped.
        let buf = vec![1u8; 256 * MB as usize];
        std::hint::black_box(&buf);
        let after = peak_memory().unwrap();
        assert!(after.phys_footprint >= before.phys_footprint.max(256 * MB));
        // Peak RSS can stay under 256 MB when the compressor takes pages
        // (seen on CI's memory-starved VM); phys_footprint counts them.
        assert!(after.rss >= before.rss && after.rss > 0);
        let f = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        set_nocache(&f).unwrap();
        let now = phys_footprint().unwrap();
        // No upper bound: tests running in parallel allocate meanwhile.
        assert!(now >= 256 * MB);
    }
}
