/*  HBVideoDownloader.h

    This file is part of the HandBrake source code.
    Homepage: <http://handbrake.fr/>.
    It may be used under the terms of the GNU General Public License. */

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

extern NSErrorDomain const HBVideoDownloaderErrorDomain;

typedef NS_ERROR_ENUM(HBVideoDownloaderErrorDomain, HBVideoDownloaderError) {
    HBVideoDownloaderErrorInvalidURL = 1,
    HBVideoDownloaderErrorUnsupportedSite,
    HBVideoDownloaderErrorDRMProtected,
    HBVideoDownloaderErrorToolNotFound,
    HBVideoDownloaderErrorDownloadFailed,
    HBVideoDownloaderErrorCancelled,
};

/// Downloads a video from a page URL (currently YouTube) using the external
/// yt-dlp tool, so the result can be opened as a HandBrake source.
@interface HBVideoDownloader : NSObject

/// Validates the URL and returns nil with an error explaining why it can't be downloaded.
+ (nullable NSURL *)validatedURLFromString:(NSString *)string error:(NSError **)error;

/// Directory downloaded videos are saved to (~/Movies/HandBrake Downloads).
+ (NSURL *)defaultDownloadDirectory;

/// Location of the yt-dlp executable, or nil if it isn't installed.
/// Can be overridden with the HBYtDlpPath user default.
+ (nullable NSString *)ytDlpPath;

/// Starts the download. Handlers are invoked on the main queue.
- (void)downloadURL:(NSURL *)url
        toDirectory:(NSURL *)directory
           progress:(void (^)(double fraction, NSString *status))progressHandler
         completion:(void (^)(NSURL * _Nullable fileURL, NSError * _Nullable error))completionHandler;

- (void)cancel;

@property (nonatomic, readonly, getter=isRunning) BOOL running;

@end

NS_ASSUME_NONNULL_END
