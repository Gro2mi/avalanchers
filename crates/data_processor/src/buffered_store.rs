//! Zarr store on the file system that leaves writing to the disk to the operating system.
//!
//! [`FilesystemStore`] calls `sync_all` on every file it writes (since zarrs_filesystem 0.3.13),
//! without an option to turn it off. A save writes two small files per run, so 1000 runs waited
//! for about 1000 flushes, which took longer than the simulations.
//!
//! [`BufferedStore`] writes the files itself and returns once the operating system has them. They
//! survive a crash of the program, but the runs saved in the last seconds before a power cut or a
//! crash of the operating system can be lost or incomplete. Everything but writing goes to
//! [`FilesystemStore`].

use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::io::{ErrorKind, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::{
    Bytes, ListableStorageTraits, MaybeBytesIterator, OffsetBytesIterator, ReadableStorageTraits,
    StorageError, StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix, WritableStorageTraits,
};
use zarrs_filesystem::{FilesystemStore, FilesystemStoreCreateError};

/// Number of locks the keys are spread over; more than the threads that save at once, so that
/// they rarely wait for each other.
const LOCKS: usize = 256;

/// See the [module documentation](self).
#[derive(Debug)]
pub struct BufferedStore {
    files: FilesystemStore,
    /// Keeps a key from being read while it is written: [`FilesystemStore`] has locks of its own,
    /// but they do not cover the writes of this store. No operation holds more than one.
    locks: Vec<RwLock<()>>,
}

impl BufferedStore {
    /// Creates a store at `base_path`.
    pub fn new<P: AsRef<Path>>(base_path: P) -> Result<Self, FilesystemStoreCreateError> {
        Ok(Self {
            files: FilesystemStore::new(base_path)?,
            locks: (0..LOCKS).map(|_| RwLock::new(())).collect(),
        })
    }

    fn lock(&self, key: &StoreKey) -> &RwLock<()> {
        let hash = BuildHasherDefault::<DefaultHasher>::default().hash_one(key.as_str());
        &self.locks[(hash % LOCKS as u64) as usize]
    }

    // The locks guard files, not data in memory, so a panic of another holder is no reason to fail.
    fn lock_read(&self, key: &StoreKey) -> RwLockReadGuard<'_, ()> {
        self.lock(key)
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_write(&self, key: &StoreKey) -> RwLockWriteGuard<'_, ()> {
        self.lock(key)
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Opens the file of `key` for writing, creating it and its directories if needed.
    fn open(&self, key: &StoreKey, truncate: bool) -> std::io::Result<File> {
        let path = self.files.key_to_fspath(key);
        let mut options = OpenOptions::new();
        options.write(true).create(true).truncate(truncate);
        match options.open(&path) {
            // the directory only has to be created for the first file in it
            Err(error) if error.kind() == ErrorKind::NotFound => {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                options.open(&path)
            }
            result => result,
        }
    }
}

impl WritableStorageTraits for BufferedStore {
    fn set(&self, key: &StoreKey, value: Bytes) -> Result<(), StorageError> {
        let _lock = self.lock_write(key);
        self.open(key, true)?.write_all(&value)?;
        Ok(())
    }

    fn set_partial_many(
        &self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator,
    ) -> Result<(), StorageError> {
        let _lock = self.lock_write(key);
        let mut file = self.open(key, false)?;
        for (offset, value) in offset_values {
            file.seek(SeekFrom::Start(offset))?;
            file.write_all(&value)?;
        }
        Ok(())
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        let _lock = self.lock_write(key);
        self.files.erase(key)
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.files.erase_prefix(prefix)
    }

    fn supports_set_partial(&self) -> bool {
        true
    }
}

impl ReadableStorageTraits for BufferedStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let _lock = self.lock_read(key);
        // reads all ranges before it returns, so the lock covers them
        self.files.get_partial_many(key, byte_ranges)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.files.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.files.supports_get_partial()
    }
}

impl ListableStorageTraits for BufferedStore {
    fn list(&self) -> Result<StoreKeys, StorageError> {
        self.files.list()
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.files.list_prefix(prefix)
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.files.list_dir(prefix)
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.files.size_prefix(prefix)
    }

    fn size(&self) -> Result<u64, StorageError> {
        self.files.size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(name: &str) -> StoreKey {
        StoreKey::new(name).unwrap()
    }

    /// Every write leaves the same files as the one of the library.
    #[test]
    fn test_writes_match_the_library_store() {
        fn write(store: &impl WritableStorageTraits) {
            store.set(&key("a/b/long"), vec![1; 100].into()).unwrap();
            // a shorter value replaces the file, nothing of the old one is left
            store.set(&key("a/b/long"), vec![2; 10].into()).unwrap();
            store.set(&key("empty"), Bytes::new()).unwrap();
            store.set(&key("part"), vec![3; 10].into()).unwrap();
            // in place, and beyond the end with a gap
            let parts = [(2, vec![4; 3].into()), (15, vec![5; 2].into())];
            store
                .set_partial_many(&key("part"), Box::new(parts.into_iter()))
                .unwrap();
            store
                .set_partial(&key("new/part"), 4, vec![6; 2].into())
                .unwrap();
            store.set(&key("gone"), vec![7].into()).unwrap();
            store.erase(&key("gone")).unwrap();
            store.erase(&key("never_there")).unwrap();
            store.set(&key("dir/gone"), vec![8].into()).unwrap();
            store
                .erase_prefix(&StorePrefix::new("dir/").unwrap())
                .unwrap();
        }

        let (dir, expected_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let store = BufferedStore::new(dir.path()).unwrap();
        let expected = FilesystemStore::new(expected_dir.path()).unwrap();
        write(&store);
        write(&expected);

        let keys = store.list().unwrap();
        assert_eq!(keys, expected.list().unwrap());
        assert_eq!(keys.len(), 4);
        for key in &keys {
            assert_eq!(store.get(key).unwrap(), expected.get(key).unwrap(), "{key}");
        }
        assert_eq!(store.get(&key("a/b/long")).unwrap().unwrap(), vec![2u8; 10]);
        assert_eq!(store.get(&key("gone")).unwrap(), None);
        assert_eq!(store.size().unwrap(), expected.size().unwrap());
    }

    /// A reader sees the old or the new value of a key, never a file that is being written.
    #[test]
    fn test_reads_never_see_a_partial_write() {
        const SIZE: usize = 1 << 18;
        let dir = tempfile::tempdir().unwrap();
        let store = BufferedStore::new(dir.path()).unwrap();
        let key = key("chunk");
        store.set(&key, vec![0; SIZE].into()).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for value in 1..=100u8 {
                    store.set(&key, vec![value; SIZE].into()).unwrap();
                }
            });
            for _ in 0..3 {
                scope.spawn(|| {
                    for _ in 0..100 {
                        let bytes = store.get(&key).unwrap().unwrap();
                        assert_eq!(bytes.len(), SIZE);
                        assert!(bytes.iter().all(|&byte| byte == bytes[0]));
                    }
                });
            }
        });
    }

    #[test]
    fn test_write_errors_are_returned() {
        let dir = tempfile::tempdir().unwrap();
        let store = BufferedStore::new(dir.path()).unwrap();
        store.set(&key("file"), vec![1].into()).unwrap();
        // "file" is a file, so nothing can be stored below it
        assert!(store.set(&key("file/below"), vec![1].into()).is_err());
    }
}
